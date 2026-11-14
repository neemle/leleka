//! Exclusive current-row storage only; no checkpoint or cross-row finite proof.
use super::{
    BindingIdentity, Cell, Context, DenseWeightCache, DeviceBuffer, Error, LayerId, ModelBinding, Q, QsaAttendBuffers,
    QsaAttentionStage, QsaPrepared, QsaReady, QsaSelectedCache, QwenStepTxn, Rc, Result, TokenLayer, admit_budget,
    attention_driver_error, download, release_retained, validate_values,
};
#[cfg(test)]
use super::{SelectedKvBytes, attend_retained, gate_retained, release, upload_bytes};
use std::cell::{RefCell, RefMut};

pub(in crate::qwen_forward) const SCRATCH_BYTES: usize = 108_544;
const SIZES: [usize; 5] = [Q * 4, Q * 4, Q * 4, Q * 4, 2560 * 4];
pub(in crate::qwen_forward) struct QsaAttentionScratch<'ctx> {
    binding: BindingIdentity,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    completed_rows: Cell<u64>,
    buffers: ScratchBuffers<'ctx>,
}
struct ScratchBuffers<'ctx> {
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    roles: [Option<DeviceBuffer<'ctx>>; 5],
    attended: Option<Box<[f32]>>,
    gated: Option<Box<[f32]>>,
}
pub(in crate::qwen_forward) struct QsaAttentionLease<'slot, 'prepared, 'ctx> {
    slot: RefMut<'slot, QsaAttentionScratch<'ctx>>,
    prepared: &'prepared QsaPrepared,
    identity: TokenLayer,
}
impl<'ctx> QsaAttentionScratch<'ctx> {
    /// Explicit factory only. Caller must create this BEFORE profile preload.
    pub(in crate::qwen_forward) fn new_experimental(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        Ok(Self {
            binding: binding.identity(),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            completed_rows: Cell::new(0),
            buffers: ScratchBuffers::new(context, failed)?,
        })
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        self.buffers.roles.iter().flatten().map(DeviceBuffer::len).sum()
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn completed_rows(&self) -> u64 {
        self.completed_rows.get()
    }
    pub(in crate::qwen_forward) fn close(self) -> Result<()> {
        self.buffers.close()
    }
    fn lease<'slot, 'prepared>(
        mut slot: RefMut<'slot, Self>,
        binding: &ModelBinding,
        context: &Context<'_>,
        prepared: &'prepared QsaPrepared,
    ) -> Result<QsaAttentionLease<'slot, 'prepared, 'ctx>> {
        prepared.validate_binding(&binding.identity())?;
        if !slot.binding.matches(&binding.identity()) || !std::ptr::eq(slot.buffers.context, context) {
            return Err(Error::IdentityMismatch);
        }
        slot.buffers.validate()?;
        slot.buffers.reset();
        Ok(QsaAttentionLease { identity: prepared.identity(), slot, prepared })
    }
}
impl<'ctx> ScratchBuffers<'ctx> {
    fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
        Self::admit(context, &failed)?;
        let mut buffers = Self { context, failed, roles: std::array::from_fn(|_| None), attended: None, gated: None };
        if let Err(primary) = buffers.allocate_roles() {
            buffers.note(primary);
            let _ = buffers.close();
            return Err(primary);
        }
        Ok(buffers)
    }
    /// The context is healthy and has room for the scratch and the transient peak of a selection.
    fn admit(context: &Context<'_>, failed: &Cell<bool>) -> Result<()> {
        if failed.get() || context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        let required = SCRATCH_BYTES.checked_add(128 * 1024 * 1024).ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes()) {
            return Err(Error::InputAllocation);
        }
        let (free, _) = context.memory_info().map_err(attention_driver_error)?;
        if free < required {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    /// One zeroed device buffer per role.
    fn allocate_roles(&mut self) -> Result<()> {
        for (index, size) in SIZES.into_iter().enumerate() {
            self.roles[index] = Some(self.context.allocate(size).map_err(attention_driver_error)?);
            let mut zero = Vec::new();
            zero.try_reserve_exact(size).map_err(|_| Error::InputAllocation)?;
            zero.resize(size, 0);
            if let Err(error) = self.roles[index].as_mut().ok_or(Error::CudaExecution)?.copy_from(&zero) {
                self.failed.set(true);
                return Err(attention_driver_error(error));
            }
        }
        Ok(())
    }
    fn validate(&self) -> Result<()> {
        if self.failed.get() || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if self.roles.iter().zip(SIZES).any(|(b, n)| b.as_ref().is_none_or(|v| v.len() != n)) {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn reset(&mut self) {
        self.attended = None;
        self.gated = None;
    }
    fn note(&self, error: Error) {
        if error == Error::CudaExecution || self.context.is_poisoned() {
            self.failed.set(true);
        }
    }
    fn put_f32(&mut self, index: usize, values: &[f32]) -> Result<()> {
        validate_values(values, Q)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(Q * 4).map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        if let Err(error) = self.roles[index].as_mut().ok_or(Error::CudaExecution)?.copy_from(&bytes) {
            // Exact original upload_retained_bytes sticky-copy policy.
            self.failed.set(true);
            return Err(attention_driver_error(error));
        }
        Ok(())
    }
    // Runtime closure is ONLY the actual selected cache's checked attend call.
    fn attend_by(
        &mut self,
        query: &[f32],
        attend: impl FnOnce(&DeviceBuffer<'ctx>, &mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<()> {
        let result = self.attend_checked(query, attend);
        if let Err(error) = result {
            self.note(error);
        }
        result
    }
    fn attend_checked(
        &mut self,
        query: &[f32],
        attend: impl FnOnce(&DeviceBuffer<'ctx>, &mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<()> {
        self.validate()?;
        if self.attended.is_some() || self.gated.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.put_f32(0, query)?;
        let (q, rest) = self.roles.split_at_mut(1);
        attend(q[0].as_ref().ok_or(Error::CudaExecution)?, rest[0].as_mut().ok_or(Error::CudaExecution)?)?;
        // Same full original attended finite readback BEFORE the gate.
        self.attended = Some(download(self.roles[1].as_ref().ok_or(Error::CudaExecution)?, Q)?);
        Ok(())
    }
    fn gate(&mut self, values: &[f32]) -> Result<()> {
        let result = self.gate_checked(values);
        if let Err(error) = result {
            self.note(error);
        }
        result
    }
    fn gate_checked(&mut self, values: &[f32]) -> Result<()> {
        self.check_gate_inputs(values)?;
        self.put_f32(2, values)?;
        let (inputs, outputs) = self.roles.split_at_mut(3);
        self.context
            .qsa_gate_f32(
                inputs[1].as_ref().ok_or(Error::CudaExecution)?,
                inputs[2].as_ref().ok_or(Error::CudaExecution)?,
                outputs[0].as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(attention_driver_error)?;
        self.gated = Some(download(outputs[0].as_ref().ok_or(Error::CudaExecution)?, Q)?);
        Ok(())
    }
    fn check_gate_inputs(&self, values: &[f32]) -> Result<()> {
        self.validate()?;
        validate_values(self.attended.as_deref().ok_or(Error::IdentityMismatch)?, Q)?;
        if self.gated.is_some() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(values, Q)
    }
    fn close(mut self) -> Result<()> {
        let primary = (self.failed.get() || self.context.is_poisoned()).then_some(Error::CudaExecution);
        self.reset();
        let cleanup = release_retained(std::mem::replace(&mut self.roles, std::array::from_fn(|_| None)));
        if cleanup.is_err() {
            self.failed.set(true);
        }
        primary.map_or(cleanup, Err)
    }
}
impl<'ctx> QsaAttentionLease<'_, '_, 'ctx> {
    fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if !self.slot.binding.matches(&binding.identity())
            || !std::ptr::eq(self.slot.buffers.context, context)
            || self.identity != self.prepared.identity()
        {
            return Err(Error::IdentityMismatch);
        }
        self.prepared.validate_binding(&binding.identity())?;
        self.slot.buffers.validate()
    }
    pub(super) fn project_out(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        cache: &DenseWeightCache<'_>,
    ) -> Result<Box<[f32]>> {
        self.validate(binding, context)?;
        let prepared = self.prepared;
        super::super::qsa_index::project_cached_out_scratch(context, binding, prepared.weights(), self, cache)
    }
    /// Attend by the selected cache, gate, and project Out: each finite boundary is read back before the next step.
    fn run(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        cache: &DenseWeightCache<'_>,
        selected: &mut QsaSelectedCache<'_>,
    ) -> Result<Box<[f32]>> {
        let prepared = self.prepared;
        self.slot.buffers.attend_by(prepared.q(), |query, output| {
            selected.attend(&binding.identity(), context, prepared, QsaAttendBuffers { query, output })
        })?;
        self.slot.buffers.gate(prepared.gate())?;
        // Out source/cache acquisition is deliberately AFTER both finite boundaries.
        let output = self.project_out(binding, context, cache)?;
        validate_values(&output, 2560)?;
        Ok(output)
    }
    pub(in crate::qwen_forward) fn gated_parts<'a>(
        &'a mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        weights: &crate::model_binding::weight_binding::QsaWeights,
    ) -> Result<(&'a DeviceBuffer<'ctx>, &'a mut DeviceBuffer<'ctx>)> {
        self.validate(binding, context)?;
        if !std::ptr::eq(weights, self.prepared.weights()) || weights.layer() != self.identity.layer().get() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(self.slot.buffers.gated.as_deref().ok_or(Error::IdentityMismatch)?, Q)?;
        let (inputs, outputs) = self.slot.buffers.roles.split_at_mut(4);
        Ok((inputs[3].as_ref().ok_or(Error::CudaExecution)?, outputs[0].as_mut().ok_or(Error::CudaExecution)?))
    }
    pub(in crate::qwen_forward) fn note_result(&self, result: &Result<Box<[f32]>>) {
        if let Err(error) = result {
            self.slot.buffers.note(*error);
        }
    }
}
impl Drop for QsaAttentionLease<'_, '_, '_> {
    fn drop(&mut self) {
        // No CUDA action. Every later loan must earn fresh full readbacks.
        self.slot.buffers.reset();
    }
}

/// The dense weight cache and the attention scratch that enable the selected QSA decode; when either is missing the
/// plain decode runs instead.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct QsaScratchLoan<'a, 'c, 's> {
    pub(in crate::qwen_forward) cache: Option<&'a DenseWeightCache<'c>>,
    pub(in crate::qwen_forward) scratch: Option<&'a RefCell<QsaAttentionScratch<'s>>>,
}

// New explicit seam only. None/non-selected delegates the entire original body.
impl QsaAttentionStage {
    pub(in crate::qwen_forward) fn decode_with_scratch(
        binding: &ModelBinding,
        layer: LayerId,
        prepared: QsaPrepared,
        txn: &mut QwenStepTxn,
        loan: QsaScratchLoan<'_, '_, '_>,
    ) -> Result<QsaReady> {
        let QsaScratchLoan { cache, scratch } = loan;
        let (Some(scratch), Some(cache)) = (scratch, cache) else {
            return Self::decode(binding, layer, prepared, txn, cache);
        };
        if !cache.has_qsa_selected() {
            return Self::decode(binding, layer, prepared, txn, Some(cache));
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Qsa);
        Self::admit_decode(binding, layer, &prepared, txn)?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let Some(mut selected) = cache.qsa_selected(binding, layer.get(), context)? else {
            return Self::decode(binding, layer, prepared, txn, Some(cache));
        };
        Self::decode_scratch(binding, prepared, txn, (cache, scratch), (context, &mut selected))
    }
    fn decode_scratch(
        binding: &ModelBinding,
        prepared: QsaPrepared,
        txn: &QwenStepTxn<'_, '_>,
        (cache, scratch): (&DenseWeightCache<'_>, &RefCell<QsaAttentionScratch<'_>>),
        (context, selected): (&Context<'_>, &mut QsaSelectedCache<'_>),
    ) -> Result<QsaReady> {
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let slot = scratch.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&slot.buffers.failed, &failed) {
            return Err(Error::IdentityMismatch);
        }
        let mut loan = QsaAttentionScratch::lease(slot, binding, context, &prepared)?;
        let output = loan.run(binding, context, cache, selected)?;
        loan.validate(binding, context)?;
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(prepared.identity().token(), prepared.identity().position())?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        loan.slot.completed_rows.set(loan.slot.completed_rows.get().saturating_add(1));
        drop(loan);
        Ok(QsaReady { identity: prepared.identity(), binding: binding.identity(), output })
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gpu;
