//! Access and teardown of `OriginalMtpFullOwner`: the validated, exclusive loan of its MTP actor, a read-only actor
//! view, and close. The actor drains its stream and closes the drafter before the retained weights it holds are
//! released, in the source order. No mutable ring reference escapes the owner, and drop closes best-effort.

use super::{Context, Error, ModelBinding, OriginalMtpActor, OriginalMtpFullOwner, Result, Stage};

impl<'ctx> OriginalMtpFullOwner<'ctx> {
    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        max_t: usize,
    ) -> Result<()> {
        if self.failed
            || self.max_t != max_t
            || !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
        {
            return Err(Error::IdentityMismatch);
        }
        self.actor.as_ref().ok_or(Error::IdentityMismatch)?.validate_context(context).map_err(driver_error)
    }

    /// The verified-session adapter loans the canonical ring from
    /// `OriginalDraftSession::with_pending_ring` and invokes this exact actor.
    /// No public mutable ring reference escapes this module.
    pub(in crate::qwen_forward) fn actor_mut(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        max_t: usize,
    ) -> Result<&mut OriginalMtpActor<'ctx>> {
        self.validate(binding, context, max_t)?;
        self.actor.as_mut().ok_or(Error::IdentityMismatch)
    }
    /// Read-only view for `device()`, `vram_bytes()`, `first_needed()`, plans.
    pub(in crate::qwen_forward) fn actor(&self) -> Result<&OriginalMtpActor<'ctx>> {
        self.actor.as_ref().ok_or(Error::IdentityMismatch)
    }

    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        // The actor drains its stream and closes the drafter before the retained
        // weights it holds are released, the same order as the source.
        self.actor.take().map_or(Ok(()), |owner| owner.close().map_err(driver_error))
    }
}
impl Drop for OriginalMtpFullOwner<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

pub(super) fn driver_error(error: leleka_cuda_driver::Error) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    match error {
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape
        | leleka_cuda_driver::Error::InvalidSize
        | leleka_cuda_driver::Error::InvalidProjectionShape => Error::InvalidDimension,
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::UnsupportedQwenOperation => Error::Unsupported(Stage::Session),
        _ => Error::CudaExecution,
    }
}
