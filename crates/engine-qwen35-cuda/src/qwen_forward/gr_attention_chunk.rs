//! Actual immutable GR producer retained across attention projection columns.
use super::{
    Cell, Context, DeviceBuffer, Error, GrRead, GrRole, GrStage, InjectedResidual, ModelBinding, QwenStepTxn, Rc,
    ResidualReady, Result, TokenLayer, admit_budget, download_f32, driver_error, upload_cached_f32, validate_streams,
    validate_values,
};
pub(in crate::qwen_forward) struct DetachedGrRead {
    ready: ResidualReady,
    injected: Cell<bool>,
    transport_failed: Option<Rc<Cell<bool>>>,
}
impl DetachedGrRead {
    // The parent creates this only from the actual completed T-bank read.
    // No caller-defined device/host association or ready boolean is admitted.
    pub(super) fn from_micro_ready(ready: ResidualReady, failed: Rc<Cell<bool>>) -> Self {
        Self { ready, injected: Cell::new(false), transport_failed: Some(failed) }
    }
    // Closed gr-parent-only interface for the retained handoff. No field or
    // caller-defined host/device association is exposed to sibling producers.
    pub(super) fn retained_handoff_available(&self) -> Result<()> {
        if self.injected.get() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn validate_retained_transport(&self, expected: &Rc<Cell<bool>>) -> Result<()> {
        self.retained_handoff_available()?;
        let actual = self.transport_failed.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(actual, expected) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn claim_retained_handoff(&self, expected: &Rc<Cell<bool>>) -> Result<()> {
        self.validate_retained_transport(expected)?;
        self.injected.set(true);
        Ok(())
    }
    pub(super) fn into_ffn_ready(self, binding: &ModelBinding, txn: &mut QwenStepTxn) -> Result<ResidualReady> {
        if self.injected.get() {
            return Err(Error::IdentityMismatch);
        }
        txn.validate_binding(&binding.identity())?;
        self.ready.validate_origin(&binding.identity(), GrRole::Ffn(self.ready.identity.layer().get()))?;
        self.ready.identity.validate(txn.token(), txn.position(), self.ready.identity.layer())?;
        validate_streams(&self.ready.streams)?;
        validate_values(&self.ready.mixed, 2560)?;
        validate_values(&self.ready.inject, 4)?;
        Ok(self.ready)
    }
    pub(in crate::qwen_forward) fn ready(&self) -> &ResidualReady {
        &self.ready
    }
    pub(in crate::qwen_forward) fn finish(&self, result: Result<InjectedResidual>) -> Result<InjectedResidual> {
        if result.is_ok() && !self.injected.get() {
            return Err(Error::IdentityMismatch);
        }
        result
    }
}
impl GrStage {
    pub(in crate::qwen_forward) fn detach_attention(
        binding: &ModelBinding,
        owner: GrRead<'_, '_>,
        txn: &mut QwenStepTxn,
    ) -> Result<DetachedGrRead> {
        Self::detach(binding, owner, txn, GrRole::Attention)
    }
    pub(in crate::qwen_forward) fn detach_ffn(
        binding: &ModelBinding,
        owner: GrRead<'_, '_>,
        txn: &mut QwenStepTxn,
    ) -> Result<DetachedGrRead> {
        Self::detach(binding, owner, txn, GrRole::Ffn)
    }
    // The producer moves out of its owner as a detached read of the given role.
    fn detach(
        binding: &ModelBinding,
        owner: GrRead<'_, '_>,
        txn: &mut QwenStepTxn,
        role: fn(u32) -> GrRole,
    ) -> Result<DetachedGrRead> {
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        let ready = &owner.ready;
        Self::validate_detaching(binding, ready, role, txn)?;
        Self::check_detach_scratch(&owner, txn)?;
        // Move the actual producer; no float reconstruction. Dropping the
        // exclusive actor scratch lease retains its eagerly charged allocation.
        let transport_failed = owner.scratch.as_ref().map(|slot| Rc::clone(&slot.failed));
        Ok(DetachedGrRead { ready: owner.ready, injected: Cell::new(false), transport_failed })
    }
    // The row of the role is the transaction's own, with finite whole witnesses.
    fn validate_detaching(
        binding: &ModelBinding,
        ready: &ResidualReady,
        role: fn(u32) -> GrRole,
        txn: &mut QwenStepTxn,
    ) -> Result<()> {
        txn.validate_binding(&binding.identity())?;
        ready.validate_origin(&binding.identity(), role(ready.identity.layer().get()))?;
        ready.identity.validate(txn.token(), txn.position(), ready.identity.layer())?;
        validate_streams(&ready.streams)?;
        validate_values(&ready.mixed, 2560)?;
        validate_values(&ready.inject, 4)
    }
    // The actor scratch lease, when there is one, belongs to this binding and the transaction's context.
    fn check_detach_scratch(owner: &GrRead<'_, '_>, txn: &mut QwenStepTxn) -> Result<()> {
        if let Some(slot) = owner.scratch.as_ref() {
            if !slot.binding.matches(&owner.ready.binding) {
                return Err(Error::IdentityMismatch);
            }
            slot.buffer(txn.cuda_context()?)?;
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn inject_detached(
        binding: &ModelBinding,
        read: &DetachedGrRead,
        block: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<InjectedResidual> {
        if read.injected.get() {
            return Err(Error::IdentityMismatch);
        }
        let ready = &read.ready;
        let context = Self::admit_detached(binding, ready, (block, block_identity), txn)?;
        read.injected.set(true);
        let mut slots = DetachedSlots::default();
        let local_failed = Cell::new(false);
        let failed = read.transport_failed.as_deref().unwrap_or(&local_failed);
        let result = slots.run(context, ready, block, failed);
        let cleanup = slots.release();
        if (cleanup.is_err() || result.as_ref().is_err_and(|error| *error == Error::CudaExecution))
            && let Some(failed) = &read.transport_failed
        {
            failed.set(true);
        }
        result.and_then(|value| cleanup.map(|()| value))
    }
    fn admit_detached<'t>(
        binding: &ModelBinding,
        ready: &ResidualReady,
        (block, block_identity): (&[f32], TokenLayer),
        txn: &'t QwenStepTxn,
    ) -> Result<&'t Context<'t>> {
        txn.validate_binding(&binding.identity())?;
        ready.validate_origin(&binding.identity(), GrRole::Attention(ready.identity.layer().get()))?;
        ready.identity.validate(txn.token(), txn.position(), ready.identity.layer())?;
        if ready.identity != block_identity {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&ready.streams)?;
        validate_values(block, 2560)?;
        validate_values(&ready.inject, 4)?;
        let context = txn.cuda_context()?;
        admit_budget(context, 2 * 40960 + 10240 + 16)?;
        Ok(context)
    }
}

// The four device buffers of one detached injection, released in reverse order of creation.
#[derive(Default)]
struct DetachedSlots<'c> {
    residual: Option<DeviceBuffer<'c>>,
    output: Option<DeviceBuffer<'c>>,
    injection: Option<DeviceBuffer<'c>>,
    candidate: Option<DeviceBuffer<'c>>,
}
impl<'c> DetachedSlots<'c> {
    fn run(
        &mut self,
        context: &'c Context<'_>,
        ready: &ResidualReady,
        block: &[f32],
        failed: &Cell<bool>,
    ) -> Result<InjectedResidual> {
        self.stage(context, ready, block, failed)?;
        context
            .gr_inject_residual_f32(
                self.residual.as_ref().ok_or(Error::CudaExecution)?,
                self.output.as_ref().ok_or(Error::CudaExecution)?,
                self.injection.as_ref().ok_or(Error::CudaExecution)?,
                self.candidate.as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(driver_error)?;
        let values = download_f32(self.candidate.as_ref().ok_or(Error::CudaExecution)?, 10240)?;
        InjectedResidual::from_candidates(ready.identity, ready.binding.clone(), ready.role, values)
    }
    // The residual streams, the block and the injection coefficients are uploaded and the candidate allocated.
    fn stage(
        &mut self,
        context: &'c Context<'_>,
        ready: &ResidualReady,
        block: &[f32],
        failed: &Cell<bool>,
    ) -> Result<()> {
        self.residual = Some(upload_cached_f32(context, &ready.streams, failed)?);
        self.output = Some(upload_cached_f32(context, block, failed)?);
        self.injection = Some(upload_cached_f32(context, &ready.inject, failed)?);
        self.candidate = Some(context.allocate(40960).map_err(driver_error)?);
        Ok(())
    }
    fn release(self) -> Result<()> {
        let mut cleanup = Ok(());
        for buffer in [self.candidate, self.injection, self.output, self.residual].into_iter().flatten() {
            let released = buffer.release().map_err(driver_error);
            if cleanup.is_ok() {
                cleanup = released;
            }
        }
        cleanup
    }
}
