//! Child of original_gpu_schedule. No externally fabricated stream receipt.
use super::{Error, OriginalGpuGraph, OriginalGpuStream, Rc, Result};
use crate::{OriginalMtpForwardProgram, OriginalMtpStepOutput};
impl<'ctx> OriginalGpuGraph<'ctx, OriginalMtpForwardProgram<'ctx>> {
    pub fn mtp_stage_coupled(&mut self, params: crate::SamplerParams, history: &[i32; 4096]) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.stage_coupled_after_actual_retirement(params, history)
    }
    pub fn mtp_output_after_launch(&mut self, stream: &mut OriginalGpuStream<'ctx>) -> Result<OriginalMtpStepOutput> {
        self.validate()?;
        stream.validate_context(self.context)?;
        if !self.launched || !self.last.as_ref().is_some_and(|s| Rc::ptr_eq(s, &stream.inner)) {
            return Err(Error::InvalidQwenShape);
        }
        let done = stream.synchronize_with_receipt()?;
        if !Rc::ptr_eq(&done.stream, &stream.inner) || done.sequence < self.last_sequence {
            return Err(Error::ContextMismatch);
        }
        self.resources_after_stream_drain(&done)?.output_after_actual_drain()
    }
}

use crate::OriginalMtpDraftProgram;
impl<'ctx> OriginalGpuGraph<'ctx, OriginalMtpDraftProgram<'ctx>> {
    /// Called only after genuine previous graph retirement. The actual verifier
    /// window is retained BEFORE enqueue; unsuccessful drain never marks it ready.
    pub(crate) fn mtp_stage_window(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        window: Rc<crate::OriginalVerifyWindow<'ctx>>,
        selection: crate::NativeHeadSelection,
        a: usize,
    ) -> Result<()> {
        self.validate()?;
        stream.validate_context(self.context)?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        let h = stream.inner.validate()?;
        self.resources.as_mut().ok_or(Error::ContextPoisoned)?.stage_round(window, selection, a, h)?;
        self.drain_unless_direct(stream)?;
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.stage_completed()
    }
    /// A staged window that is not read in place waits for the actual stream drain first.
    fn drain_unless_direct(&self, stream: &mut OriginalGpuStream<'ctx>) -> Result<()> {
        if !self.resources.as_ref().ok_or(Error::ContextPoisoned)?.uses_direct_verifier_window() {
            let done = stream.synchronize_with_receipt()?;
            if !Rc::ptr_eq(&done.stream, &stream.inner) {
                return Err(Error::ContextMismatch);
            }
        }
        Ok(())
    }
    pub(crate) fn mtp_stage_first_after_capture(&mut self) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.stage_first_after_capture()
    }
    pub(crate) fn mtp_stage_chain(&mut self) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.stage_chain()
    }
    /// `mtp_stage_chain` for a step enqueued behind a step that is still in flight on the same stream.
    pub(crate) fn mtp_stage_chain_ahead(&mut self) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.stage_chain_ahead()
    }
    /// The output of a step that is already drained: `done` is the receipt of ONE stream drain after the last step
    /// of a run enqueued back to back. `check_flags` reads the shared numerical flag words (last step of the run).
    pub(crate) fn mtp_finish_drained(
        &mut self,
        done: &crate::OriginalStreamDrained<'ctx>,
        check_flags: bool,
    ) -> Result<OriginalMtpStepOutput> {
        self.validate()?;
        if !self.launched {
            return Err(Error::InvalidQwenShape);
        }
        self.resources_after_stream_drain(done)?.finish_after_drain_flags(check_flags)
    }
    pub(crate) fn mtp_stage_sampling(&mut self, params: crate::SamplerParams, history: &[i32; 4096]) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.stage_sampling(params, history)
    }
    pub(crate) fn mtp_finish_step(&mut self, stream: &mut OriginalGpuStream<'ctx>) -> Result<OriginalMtpStepOutput> {
        self.validate()?;
        stream.validate_context(self.context)?;
        if !self.launched || !self.last.as_ref().is_some_and(|s| Rc::ptr_eq(s, &stream.inner)) {
            return Err(Error::InvalidQwenShape);
        }
        let done = stream.synchronize_with_receipt()?;
        if !Rc::ptr_eq(&done.stream, &stream.inner) || done.sequence < self.last_sequence {
            return Err(Error::ContextMismatch);
        }
        self.resources_after_stream_drain(&done)?.finish_after_drain()
    }
}
impl OriginalGpuGraph<'_, OriginalMtpDraftProgram<'_>> {
    pub(crate) fn mtp_resource_metadata(&self) -> Result<usize> {
        self.validate()?;
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.metadata_bytes()
    }
}
