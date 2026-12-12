//! Registration of dense matrices (raw, F32, BF16, GR roles, the retained PLE matrices) into the cache with byte and
//! finite checks, plus binding validation and the router, GR, PLE and native batch scratch loans.

use super::{
    Context, DenseWeightCache, DeviceRef, Error, GrBatchInjectWorkspace, GrResident, GrRole, GrScratch, ModelBinding,
    PleMatrixRole, PleResident, PleWeights, RESERVE, Rc, RefMut, Result, RouterLease, RouterScratch, binding_error,
    driver_error,
};

/// The role, row count and byte size a retained PLE matrix must have; any other matrix is refused.
struct ExpectedPleMatrix {
    role: PleMatrixRole,
    rows: usize,
    size_bytes: usize,
}

impl<'ctx> DenseWeightCache<'ctx> {
    pub(in super::super) fn add(&mut self, bytes: &[u8], source_bytes: usize) -> Result<usize> {
        if self
            .context
            .allocated_bytes()
            .checked_add(bytes.len())
            .and_then(|n| n.checked_add(RESERVE))
            .is_none_or(|n| n > self.context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let mut b = self.slabs.as_mut().ok_or(Error::IdentityMismatch)?.allocate(bytes.len()).map_err(driver_error)?;
        if let Err(error) = b.copy_from(bytes) {
            let primary = driver_error(error);
            let _ = b.release();
            return Err(primary);
        }
        let index = self.buffers.len();
        self.buffers.push(DeviceRef::from_slice(b));
        let mut c = self.counters.get();
        c.matrices = c.matrices.checked_add(1).ok_or(Error::Overflow)?;
        c.read_bytes = c.read_bytes.checked_add(source_bytes as u64).ok_or(Error::Overflow)?;
        c.upload_bytes = c.upload_bytes.checked_add(bytes.len() as u64).ok_or(Error::Overflow)?;
        self.counters.set(c);
        Ok(index)
    }
    pub(in super::super) fn add_f32(&mut self, values: &[f32]) -> Result<usize> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for v in values {
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add(&bytes, bytes.len())
    }
    pub(in super::super) fn add_bf16(&mut self, values: &[u16], source_bytes: usize) -> Result<usize> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(2).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for v in values {
            if !f32::from_bits(u32::from(*v) << 16).is_finite() {
                return Err(Error::NonFinite);
            }
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add(&bytes, source_bytes)
    }
    pub(in super::super) fn add_gr(&mut self, binding: &ModelBinding, role: GrRole) -> Result<()> {
        let weights = Rc::new(binding.gr_weights(role).map_err(binding_error)?);
        let source_bytes = binding.gr_source_bytes(role).map_err(binding_error)?;
        let buffers = [
            Some(self.add_f32(weights.norm())?),
            Some(self.add_bf16(weights.down(), source_bytes[1])?),
            Some(self.add_bf16(weights.up(), source_bytes[2])?),
            weights.inject().map(|v| self.add_bf16(v, source_bytes[3])).transpose()?,
        ];
        self.gr.push(GrResident { owner: self.owner.clone(), weights, buffers });
        Ok(())
    }
    fn ple_conv_bytes(weights: &PleWeights) -> Result<Vec<u8>> {
        let mut conv = Vec::new();
        conv.try_reserve_exact(weights.conv().len() * 2).map_err(|_| Error::InputAllocation)?;
        for v in weights.conv() {
            if !leleka_quant_core::f16_bits_to_f32(*v).is_finite() {
                return Err(Error::NonFinite);
            }
            conv.extend_from_slice(&v.to_le_bytes());
        }
        Ok(conv)
    }
    fn add_ple_matrix(
        &mut self,
        binding: &ModelBinding,
        weights: &PleWeights,
        expected: ExpectedPleMatrix,
    ) -> Result<usize> {
        let ExpectedPleMatrix { role, rows, size_bytes } = expected;
        let matrix = binding.ple_matrix_full(weights, role).map_err(binding_error)?;
        if matrix.rows() != rows || matrix.bytes().len() != size_bytes {
            return Err(Error::InvalidDimension);
        }
        let index = self.add(matrix.bytes(), matrix.bytes().len())?;
        drop(matrix);
        Ok(index)
    }
    pub(in super::super) fn add_ple(&mut self, binding: &ModelBinding) -> Result<()> {
        let weights = Rc::new(binding.ple_weights().map_err(binding_error)?);
        // Key retains one complete immutable matrix with the same total byte
        // charge as its former 160 tiles; per-row projection math is unchanged.
        let (n, hc) = (binding.dims().n, binding.dims().hc_width());
        let key_matrix = ExpectedPleMatrix { role: PleMatrixRole::Key, rows: hc, size_bytes: n * hc * 2 };
        let key = self.add_ple_matrix(binding, &weights, key_matrix)?;
        // Value retains one whole immutable matrix; forty CTAs keep the original row arithmetic.
        let value_matrix = ExpectedPleMatrix { role: PleMatrixRole::Value, rows: n, size_bytes: n * n * 2 };
        let value = self.add_ple_matrix(binding, &weights, value_matrix)?;
        let conv = Self::ple_conv_bytes(&weights)?;
        let aux = [
            self.add_f32(weights.norm_key())?,
            self.add_f32(weights.norm_query())?,
            self.add_f32(weights.norm_conv())?,
            self.add(&conv, conv.len())?,
        ];
        self.ple = Some(PleResident { owner: self.owner.clone(), weights, key, value, aux });
        Ok(())
    }
    pub(in super::super::super) fn validate(&self, binding: &ModelBinding) -> Result<()> {
        self.check(binding)?;
        binding.validate_dense_sources().map_err(binding_error)?;
        binding.validate_ple_sources().map_err(binding_error)
    }
    pub(in super::super) fn check(&self, binding: &ModelBinding) -> Result<()> {
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        if self.mirror_failed.get() {
            #[cfg(test)]
            eprintln!(
                "PUBLIC CUDA stage=dense-cache-fence shared_failed=true context_poisoned={} allocated={} budget={}",
                self.context.is_poisoned(),
                self.context.allocated_bytes(),
                self.context.budget_bytes()
            );
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    pub(in super::super::super) fn retained_context(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&'ctx Context<'ctx>> {
        self.check(binding)?;
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(self.context)
    }
    pub(in super::super::super) fn router_scratch<'loan>(
        &'loan self,
        binding: &ModelBinding,
        context: &Context<'_>,
        source: &'loan super::super::super::gr::ResidualReady,
    ) -> Result<Option<RouterLease<'loan, 'ctx>>> {
        self.retained_context(binding, context)?;
        let Some(slot) = &self.workspaces.router_scratch else {
            return Ok(None);
        };
        // This matrix is an actual immutable buffer created by this cache on
        // the retained Context for this bound layer; no external view is used.
        let matrix = self.router(binding, source.identity().layer().get())?;
        let slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        RouterScratch::lease(slot, &self.binding, context, source, matrix).map(Some)
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_router_witness(&self) -> Result<u64> {
        self.workspaces
            .router_scratch
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow()
            .map(|slot| slot.completed())
            .map_err(|_| Error::IdentityMismatch)
    }
    pub(in super::super::super) fn gr_scratch(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<RefMut<'_, GrScratch<'ctx>>> {
        self.retained_context(binding, context)?;
        self.workspaces
            .gr_scratch
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn gr_batch_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, GrBatchInjectWorkspace<'ctx>>>> {
        let Some(slot) = &self.workspaces.gr_batch_workspace else {
            return Ok(None);
        };
        self.retained_context(binding, context)?;
        slot.try_borrow_mut().map(Some).map_err(|_| Error::IdentityMismatch)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn ple_queue(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::PleClosedQueue<'ctx>>>> {
        self.retained_context(binding, context)?;
        self.workspaces
            .ple_queue
            .as_ref()
            .map(|queue| queue.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn native_batch_workspace(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::NativeBatchWorkspace<'ctx>>>> {
        self.retained_context(binding, context)?;
        self.workspaces
            .native_batch_workspace
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn ple_batch_queue(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Option<RefMut<'_, leleka_cuda_driver::PleBatchQueue<'ctx>>>> {
        self.retained_context(binding, context)?;
        self.workspaces
            .ple_batch_queue
            .as_ref()
            .map(|slot| slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch))
            .transpose()
    }
}
