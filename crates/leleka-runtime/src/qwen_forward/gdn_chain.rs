//! Step-local actual CUDA products; canonical finite host readbacks stay intact.
use super::{
    BindingIdentity, CHANNELS, Context, DeviceBuffer, Error, GdnMatrixKind, HISTORY_ELEMENTS,
    Result, TokenLayer, VALUES, allocate, dispatch_projection, download, driver_error,
    validate_values,
};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Role {
    Input,
    Qkv,
    History,
    Conv,
    NextHistory,
    Raw,
    H,
    Qk,
    Alpha,
    BetaRaw,
    Dt,
    A,
    Gate,
    Beta,
    Readout,
    Z,
    Gamma,
    Normalized,
    Out,
}
impl Role {
    fn count(self) -> usize {
        match self {
            Self::Input | Self::Out => 2560,
            Self::Qkv | Self::Raw | Self::H | Self::Qk => CHANNELS,
            Self::History | Self::NextHistory => HISTORY_ELEMENTS,
            Self::Conv => 4 * CHANNELS,
            Self::Alpha | Self::BetaRaw | Self::Dt | Self::A | Self::Gate | Self::Beta => 48,
            Self::Readout | Self::Z | Self::Normalized => VALUES,
            Self::Gamma => 128,
        }
    }
}
pub(super) struct Product {
    slot: usize,
    role: Role,
    epoch: Rc<()>,
    values: Box<[f32]>,
}
impl Product {
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn into_values(self) -> Box<[f32]> {
        self.values
    }
}
pub(super) struct Chain<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    identity: TokenLayer,
    epoch: Rc<()>,
    failed: Rc<Cell<bool>>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
}
impl<'ctx> Chain<'ctx> {
    pub(super) fn new(
        context: &'ctx Context<'ctx>,
        binding: BindingIdentity,
        identity: TokenLayer,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        if identity.layer().get() >= 48 || identity.layer().get() % 4 == 3 {
            return Err(Error::InvalidLayer);
        }
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(32)
            .map_err(|_| Error::InputAllocation)?;
        Ok(Self {
            context,
            binding,
            identity,
            epoch: Rc::new(()),
            failed,
            buffers,
        })
    }
    pub(super) fn validate(
        &self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        identity: TokenLayer,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context)
            || !self.binding.matches(binding)
            || self.identity != identity
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn scope_key(&self) -> Rc<()> {
        self.epoch.clone()
    }
    fn check(&self) -> Result<()> {
        if self.failed.get() {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
    pub(super) fn buffer(&self, product: &Product, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        if product.role != role || !Rc::ptr_eq(&self.epoch, &product.epoch) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&product.values, role.count())?;
        let buffer = self
            .buffers
            .get(product.slot)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if buffer.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    fn track(&mut self, role: Role, buffer: DeviceBuffer<'ctx>, values: Box<[f32]>) -> Product {
        let slot = self.buffers.len();
        self.buffers.push(Some(buffer));
        Product {
            slot,
            role,
            epoch: self.epoch.clone(),
            values,
        }
    }
    pub(super) fn upload(&mut self, role: Role, values: &[f32]) -> Result<Product> {
        self.check()?;
        if !matches!(
            role,
            Role::Input | Role::History | Role::Conv | Role::Dt | Role::A | Role::Gamma
        ) {
            return Err(Error::IdentityMismatch);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        validate_values(values, role.count())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len() * 4)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut host = Vec::new();
        host.try_reserve_exact(values.len())
            .map_err(|_| Error::InputAllocation)?;
        host.extend_from_slice(values);
        let mut buffer = allocate(self.context, role.count())?;
        if let Err(error) = buffer.copy_from(&bytes) {
            let primary = driver_error(error);
            self.note(primary);
            self.free(buffer);
            return Err(primary);
        }
        Ok(self.track(role, buffer, host.into_boxed_slice()))
    }
    fn note(&self, error: Error) {
        if error == Error::CudaExecution {
            self.failed.set(true);
        }
    }
    fn free(&self, buffer: DeviceBuffer<'ctx>) -> Option<Error> {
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
    fn produce<const N: usize>(
        &mut self,
        roles: [Role; N],
        operation: impl FnOnce(&Self, &mut [DeviceBuffer<'ctx>]) -> Result<[Box<[f32]>; N]>,
    ) -> Result<[Product; N]> {
        self.check()?;
        self.buffers
            .try_reserve(N)
            .map_err(|_| Error::InputAllocation)?;
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(N)
            .map_err(|_| Error::InputAllocation)?;
        let mut products = Vec::new();
        products
            .try_reserve_exact(N)
            .map_err(|_| Error::InputAllocation)?;
        let result = (|| {
            for role in roles {
                buffers.push(allocate(self.context, role.count())?);
            }
            operation(self, &mut buffers)
        })();
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                self.note(primary);
                for buffer in buffers {
                    self.free(buffer);
                }
                return Err(primary);
            }
        };
        for ((buffer, values), role) in buffers.into_iter().zip(values).zip(roles) {
            products.push(self.track(role, buffer, values));
        }
        products.try_into().map_err(|_| Error::IdentityMismatch)
    }
    pub(super) fn project(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        source: &DeviceBuffer<'_>,
        role: Role,
    ) -> Result<Product> {
        let columns = match role {
            Role::Qkv | Role::Alpha | Role::BetaRaw | Role::Z => 2560,
            _ => return Err(Error::IdentityMismatch),
        };
        let [product] = self.produce([role], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                source,
                &mut out[0],
                kind,
                columns,
                role.count(),
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], role.count())?])
        })?;
        Ok(product)
    }
    pub(super) fn project_out(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        normalized: &Product,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Out], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                chain.buffer(normalized, Role::Normalized)?,
                &mut out[0],
                kind,
                VALUES,
                2560,
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], 2560)?])
        })?;
        Ok(product)
    }
    pub(super) fn convolve(
        &mut self,
        history: &Product,
        qkv: &Product,
        weights: &DeviceBuffer<'_>,
    ) -> Result<(Product, Product)> {
        let [next, _raw, h] =
            self.produce([Role::NextHistory, Role::Raw, Role::H], |chain, out| {
                let (next, rest) = out.split_at_mut(1);
                let (raw, h) = rest.split_at_mut(1);
                chain
                    .context
                    .gdn_conv_silu_f32(
                        chain.buffer(history, Role::History)?,
                        chain.buffer(qkv, Role::Qkv)?,
                        weights,
                        &mut next[0],
                        &mut raw[0],
                        &mut h[0],
                    )
                    .map_err(driver_error)?;
                let raw_values = download(&raw[0], CHANNELS)?;
                let next_values = download(&next[0], HISTORY_ELEMENTS)?;
                let h_values = download(&h[0], CHANNELS)?;
                Ok([next_values, raw_values, h_values])
            })?;
        Ok((next, h))
    }
    pub(super) fn normalize_qk(&mut self, h: &Product, epsilon: f32) -> Result<Product> {
        let [product] = self.produce([Role::Qk], |chain, out| {
            // Fixed ABI writes only4096 words; preserve original initialized tail.
            out[0]
                .copy_from(&[0u8; CHANNELS * 4])
                .map_err(driver_error)?;
            chain
                .context
                .gdn_qk_l2_f32(chain.buffer(h, Role::H)?, &mut out[0], epsilon)
                .map_err(driver_error)?;
            Ok([download(&out[0], CHANNELS)?])
        })?;
        Ok(product)
    }
    pub(super) fn gates(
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
    pub(super) fn import_readout(
        &mut self,
        readout: super::mirror::MirrorReadout<'ctx>,
        prior: &super::GdnPrior,
    ) -> Result<Product> {
        self.check()?;
        if !prior.mirror_admits(&self.binding, self.identity.layer().get()) {
            return Err(Error::IdentityMismatch);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        let (buffer, values) = readout.into_parts(
            self.context,
            &self.failed,
            prior,
            self.identity,
            &self.epoch,
        )?;
        Ok(self.track(Role::Readout, buffer, values))
    }
    pub(super) fn out_norm(
        &mut self,
        readout: &Product,
        z: &Product,
        gamma: &DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Normalized], |chain, out| {
            chain
                .context
                .gdn_out_norm_f32(
                    chain.buffer(readout, Role::Readout)?,
                    chain.buffer(z, Role::Z)?,
                    gamma,
                    &mut out[0],
                    epsilon,
                )
                .map_err(driver_error)?;
            Ok([download(&out[0], VALUES)?])
        })?;
        Ok(product)
    }
    pub(super) fn drain(&mut self) -> Result<()> {
        // Epoch change makes all old capabilities invalid even when slots are reused.
        self.epoch = Rc::new(());
        let mut error = None;
        while let Some(buffer) = self.buffers.pop() {
            if let Some(buffer) = buffer
                && let Some(failure) = self.free(buffer)
            {
                error.get_or_insert(failure);
            }
        }
        error.map_or(Ok(()), Err)
    }
    pub(super) fn finish(mut self) -> Result<()> {
        self.drain()
    }
}
impl Drop for Chain<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "gdn_chain_reuse_gpu.rs"]
mod gpu_tests;
