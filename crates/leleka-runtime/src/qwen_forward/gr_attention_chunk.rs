//! Actual immutable GR producer retained across attention projection columns.
use super::*;
pub(in crate::qwen_forward) struct DetachedGrRead {
    ready: ResidualReady,
    injected: Cell<bool>,
    transport_failed: Option<Rc<Cell<bool>>>,
}
impl DetachedGrRead {
// The parent creates this only from the actual completed T-bank read.
// No caller-defined device/host association or ready boolean is admitted.
pub(super) fn from_micro_ready(ready: ResidualReady, failed: Rc<Cell<bool>>) -> Self {
    Self {
        ready,
        injected: Cell::new(false),
        transport_failed: Some(failed),
    }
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
        let actual = self
            .transport_failed
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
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
    pub(super) fn into_ffn_ready(
        self,
        binding: &ModelBinding,
        txn: &mut QwenStepTxn,
    ) -> Result<ResidualReady> {
        if self.injected.get() {
            return Err(Error::IdentityMismatch);
        }
        txn.validate_binding(&binding.identity())?;
        self.ready.validate_origin(
            &binding.identity(),
            GrRole::Ffn(self.ready.identity.layer().get()),
        )?;
        self.ready
            .identity
            .validate(txn.token(), txn.position(), self.ready.identity.layer())?;
        validate_streams(&self.ready.streams)?;
        validate_values(&self.ready.mixed, 2560)?;
        validate_values(&self.ready.inject, 4)?;
        Ok(self.ready)
    }
    pub(in crate::qwen_forward) fn ready(&self) -> &ResidualReady {
        &self.ready
    }
    pub(in crate::qwen_forward) fn finish(
        &self,
        result: Result<InjectedResidual>,
    ) -> Result<InjectedResidual> {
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
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        let ready = &owner.ready;
        txn.validate_binding(&binding.identity())?;
        ready.validate_origin(
            &binding.identity(),
            GrRole::Attention(ready.identity.layer().get()),
        )?;
        ready
            .identity
            .validate(txn.token(), txn.position(), ready.identity.layer())?;
        validate_streams(&ready.streams)?;
        validate_values(&ready.mixed, 2560)?;
        validate_values(&ready.inject, 4)?;
        if let Some(slot) = owner.scratch.as_ref() {
            if !slot.binding.matches(&ready.binding) {
                return Err(Error::IdentityMismatch);
            }
            slot.buffer(txn.cuda_context()?)?;
        }
        // Move the actual producer; no float reconstruction. Dropping the
        // exclusive actor scratch lease retains its eagerly charged allocation.
        let transport_failed = owner.scratch.as_ref().map(|slot| Rc::clone(&slot.failed));
        Ok(DetachedGrRead {
            ready: owner.ready,
            injected: Cell::new(false),
            transport_failed,
        })
    }
    pub(in crate::qwen_forward) fn detach_ffn(
        binding: &ModelBinding,
        owner: GrRead<'_, '_>,
        txn: &mut QwenStepTxn,
    ) -> Result<DetachedGrRead> {
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        let ready = &owner.ready;
        txn.validate_binding(&binding.identity())?;
        ready.validate_origin(
            &binding.identity(),
            GrRole::Ffn(ready.identity.layer().get()),
        )?;
        ready
            .identity
            .validate(txn.token(), txn.position(), ready.identity.layer())?;
        validate_streams(&ready.streams)?;
        validate_values(&ready.mixed, 2560)?;
        validate_values(&ready.inject, 4)?;
        if let Some(slot) = owner.scratch.as_ref() {
            if !slot.binding.matches(&ready.binding) {
                return Err(Error::IdentityMismatch);
            }
            slot.buffer(txn.cuda_context()?)?;
        }
        // Move the actual producer; no float reconstruction. Dropping the
        // exclusive actor scratch lease retains its eagerly charged allocation.
        let transport_failed = owner.scratch.as_ref().map(|slot| Rc::clone(&slot.failed));
        Ok(DetachedGrRead {
            ready: owner.ready,
            injected: Cell::new(false),
            transport_failed,
        })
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
        txn.validate_binding(&binding.identity())?;
        ready.validate_origin(
            &binding.identity(),
            GrRole::Attention(ready.identity.layer().get()),
        )?;
        ready
            .identity
            .validate(txn.token(), txn.position(), ready.identity.layer())?;
        if ready.identity != block_identity {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&ready.streams)?;
        validate_values(block, 2560)?;
        validate_values(&ready.inject, 4)?;
        let context = txn.cuda_context()?;
        admit_budget(context, 2 * 40960 + 10240 + 16)?;
        read.injected.set(true);
        let (mut residual, mut output, mut injection, mut candidate) = (None, None, None, None);
        let local_failed = Cell::new(false);
        let failed = read.transport_failed.as_deref().unwrap_or(&local_failed);
        let result = (|| {
            residual = Some(upload_cached_f32(context, &ready.streams, failed)?);
            output = Some(upload_cached_f32(context, block, failed)?);
            injection = Some(upload_cached_f32(context, &ready.inject, failed)?);
            candidate = Some(context.allocate(40960).map_err(driver_error)?);
            context
                .gr_inject_residual_f32(
                    residual.as_ref().ok_or(Error::CudaExecution)?,
                    output.as_ref().ok_or(Error::CudaExecution)?,
                    injection.as_ref().ok_or(Error::CudaExecution)?,
                    candidate.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error)?;
            let values = download_f32(candidate.as_ref().ok_or(Error::CudaExecution)?, 10240)?;
            InjectedResidual::from_candidates(
                ready.identity,
                ready.binding.clone(),
                ready.role,
                values,
            )
        })();
        let mut cleanup = Ok(());
        for buffer in [candidate, injection, output, residual]
            .into_iter()
            .flatten()
        {
            let released = buffer.release().map_err(driver_error);
            if cleanup.is_ok() {
                cleanup = released;
            }
        }
        if (cleanup.is_err()
            || result
                .as_ref()
                .is_err_and(|error| *error == Error::CudaExecution))
            && let Some(failed) = &read.transport_failed
        {
            failed.set(true);
        }
        result.and_then(|value| cleanup.map(|()| value))
    }
}
