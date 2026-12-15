//! The scalar (host-readback) stages of the GDN chain: upload, projection, convolution, q/k normalisation, gates.
//! Each producer runs its own kernel and its own finite readback; callers never hand in a separate numeric proof.
use crate::qwen_forward::gdn::shape_of;

use super::{
    Chain, DeviceBuffer, Error, GdnMatrixKind, GdnMatrixLayout, GdnShape, Product, QkReturn, QkScratch, Rc,
    ReadoutClaim, Result, Role, allocate, dispatch_projection, download, driver_error, normalize_retained_qk,
    validate_values,
};

impl<'ctx> Chain<'ctx> {
    pub(in super::super) fn upload_values(&mut self, role: Role, values: &[f32]) -> Result<Product> {
        self.check()?;
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        validate_values(values, role.count(shape_of(self.context)))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(values.len() * 4).map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut host = Vec::new();
        host.try_reserve_exact(values.len()).map_err(|_| Error::InputAllocation)?;
        host.extend_from_slice(values);
        let mut buffer = allocate(self.context, role.count(shape_of(self.context)))?;
        if let Err(error) = buffer.copy_from(&bytes) {
            let primary = driver_error(error);
            self.note(primary);
            self.free(buffer);
            return Err(primary);
        }
        Ok(self.track(role, buffer, host.into_boxed_slice()))
    }
    pub(in super::super) fn note(&self, error: Error) {
        if error == Error::CudaExecution {
            self.failed.set(true);
        }
    }
    // Latch a CUDA refusal in the shared flag and hand the same result back.
    pub(in super::super) fn note_err<T>(&self, result: Result<T>) -> Result<T> {
        if let Err(primary) = &result {
            self.note(*primary);
        }
        result
    }
    pub(in super::super) fn free(&self, buffer: DeviceBuffer<'ctx>) -> Option<Error> {
        match buffer.release() {
            Ok(()) => None,
            Err(error) => {
                self.failed.set(true);
                Some(driver_error(error))
            }
        }
    }
    // Producers perform the kernel and all mandatory finite D2H themselves.
    // Callers never provide a separately computed numeric proof for a buffer.
    pub(in super::super) fn produce<const N: usize>(
        &mut self,
        roles: [Role; N],
        operation: impl FnOnce(&Self, &mut [DeviceBuffer<'ctx>]) -> Result<[Box<[f32]>; N]>,
    ) -> Result<[Product; N]> {
        self.check()?;
        self.buffers.try_reserve(N).map_err(|_| Error::InputAllocation)?;
        let mut buffers = Vec::new();
        buffers.try_reserve_exact(N).map_err(|_| Error::InputAllocation)?;
        let mut products = Vec::new();
        products.try_reserve_exact(N).map_err(|_| Error::InputAllocation)?;
        let result = (|| {
            for role in roles {
                buffers.push(self.take_produce_buffer(role)?);
            }
            operation(self, &mut buffers)
        })();
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                self.note(primary);
                self.release_produce_buffers(buffers, &roles);
                return Err(primary);
            }
        };
        for ((buffer, values), role) in buffers.into_iter().zip(values).zip(roles) {
            products.push(self.track(role, buffer, values));
        }
        products.try_into().map_err(|_| Error::IdentityMismatch)
    }
    // The fixed verification-pool buffer of a role when the pool has one, else a fresh allocation.
    fn take_produce_buffer(&self, role: Role) -> Result<DeviceBuffer<'ctx>> {
        let fixed = self
            .verification_pool
            .as_ref()
            .map(|pool| pool.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take(role))
            .transpose()?
            .flatten();
        match fixed {
            Some(buffer) => Ok(buffer),
            None => allocate(self.context, role.count(shape_of(self.context))),
        }
    }
    fn release_produce_buffers(&self, buffers: Vec<DeviceBuffer<'ctx>>, roles: &[Role]) {
        for (buffer, role) in buffers.into_iter().zip(roles.iter().copied()) {
            if self.verification_pool.is_some() && matches!(role, Role::Qk | Role::H | Role::Gate | Role::Beta) {
                self.return_fixed(role, buffer);
            } else {
                self.free(buffer);
            }
        }
    }
    pub(in super::super::super) fn project(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        source: &DeviceBuffer<'_>,
        role: Role,
    ) -> Result<Product> {
        let columns = match role {
            Role::Qkv | Role::Alpha | Role::BetaRaw | Role::Z => shape_of(self.context).mixed,
            _ => return Err(Error::IdentityMismatch),
        };
        let [product] = self.produce([role], |chain, out| {
            let rows = role.count(shape_of(chain.context));
            let layout = GdnMatrixLayout { kind, columns, rows };
            dispatch_projection(chain.context, matrix, source, &mut out[0], layout).map_err(driver_error)?;
            Ok([download(&out[0], rows)?])
        })?;
        Ok(product)
    }
    pub(in super::super::super) fn project_out(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        normalized: &Product,
    ) -> Result<Product> {
        let shape = shape_of(self.context);
        let [product] = self.produce([Role::Out], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                chain.buffer(normalized, Role::Normalized)?,
                &mut out[0],
                GdnMatrixLayout { kind, columns: shape.values, rows: shape.mixed },
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], shape.mixed)?])
        })?;
        Ok(product)
    }
    pub(in super::super::super) fn convolve(
        &mut self,
        history: &Product,
        qkv: &Product,
        weights: &DeviceBuffer<'_>,
    ) -> Result<(Product, Product)> {
        let [next, _raw, h] = self.produce([Role::NextHistory, Role::Raw, Role::H], |chain, out| {
            let (next, rest) = out.split_at_mut(1);
            let (raw, h) = rest.split_at_mut(1);
            chain
                .context
                .gdn_conv_silu_f32(
                    chain.buffer(history, Role::History)?,
                    chain.buffer(qkv, Role::Qkv)?,
                    weights,
                    leleka_cuda_driver::GdnConvResult {
                        next_history: &mut next[0],
                        raw: &mut raw[0],
                        activated: &mut h[0],
                    },
                )
                .map_err(driver_error)?;
            let shape = shape_of(chain.context);
            let raw_values = download(&raw[0], shape.channels)?;
            let next_values = download(&next[0], shape.history)?;
            let h_values = download(&h[0], shape.channels)?;
            Ok([next_values, raw_values, h_values])
        })?;
        Ok((next, h))
    }
    pub(in super::super::super) fn normalize_qk(&mut self, h: &Product, epsilon: f32) -> Result<Product> {
        if let Some(owner) = self.qk_workspace.clone() {
            return self.normalize_qk_retained(owner, h, epsilon);
        }
        let [product] = self.produce([Role::Qk], |chain, out| {
            // Fixed ABI writes only4096 words; preserve original initialized tail.
            let channels = shape_of(chain.context).channels;
            out[0].copy_from(&vec![0u8; channels * 4]).map_err(driver_error)?;
            chain.context.gdn_qk_l2_f32(chain.buffer(h, Role::H)?, &mut out[0], epsilon).map_err(driver_error)?;
            Ok([download(&out[0], channels)?])
        })?;
        Ok(product)
    }
    fn normalize_qk_retained(&mut self, owner: Rc<QkScratch<'ctx>>, h: &Product, epsilon: f32) -> Result<Product> {
        self.check()?;
        if self.qk_return.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let mut buffer = owner.take(self.context, &self.binding, &self.failed)?;
        let operation =
            self.buffer(h, Role::H).and_then(|h| normalize_retained_qk(self.context, h, &mut buffer, epsilon));
        let values = match operation {
            Ok(values) => values,
            Err(primary) => {
                self.note(primary);
                let _ = owner.put(buffer);
                return Err(primary);
            }
        };
        let product = self.track(Role::Qk, buffer, values);
        self.qk_return =
            Some(QkReturn { owner, slot: product.slot, row: self.identity, epoch: Rc::clone(&self.epoch) });
        Ok(product)
    }
    pub(in super::super::super) fn gates(
        &mut self,
        alpha: &Product,
        beta: &Product,
        dt: &DeviceBuffer<'_>,
        a: &DeviceBuffer<'_>,
    ) -> Result<(Product, Product)> {
        let [sigmoid, gate] = self.produce([Role::Beta, Role::Gate], |chain, out| {
            chain
                .context
                .gdn_beta_sigmoid_f32(chain.buffer(beta, Role::BetaRaw)?, &mut out[0])
                .map_err(driver_error)?;
            // Read and validate sigmoid before invoking gate, matching legacy.
            let sigmoid = download(&out[0], 48)?;
            chain
                .context
                .gdn_gate_softplus_f32(chain.buffer(alpha, Role::Alpha)?, dt, a, &mut out[1])
                .map_err(driver_error)?;
            Ok([sigmoid, download(&out[1], 48)?])
        })?;
        Ok((gate, sigmoid))
    }
    pub(in super::super::super) fn import_readout(
        &mut self,
        readout: super::super::super::mirror::MirrorReadout<'ctx>,
        prior: &super::super::super::GdnPrior,
    ) -> Result<Product> {
        self.check()?;
        if !prior.mirror_admits(&self.binding, self.identity.layer().get()) {
            return Err(Error::IdentityMismatch);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let claim = ReadoutClaim {
            context: self.context,
            failed: &self.failed,
            prior,
            identity: self.identity,
            scope: &self.epoch,
        };
        let (buffer, values) = readout.into_parts(claim)?;
        Ok(self.track(Role::Readout, buffer, values))
    }
}
