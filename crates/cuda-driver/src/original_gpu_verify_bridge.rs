//! Child of original_gpu_schedule: consume a real post-window drain without an
//! extra compute fence. Capture-only graphs never authorize head readback.
use super::*;
use crate::original_verify::OriginalVerifyGraphResources;
use crate::{NativeHeadSampling, NativeHeadSelection, OriginalNativeHeadGraphResources};
impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>>
    OriginalGpuGraph<'ctx, R>
{
    pub fn verifier_head_after_drain(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        done: &OriginalStreamDrained<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
    ) -> Result<NativeHeadSelection> {
        self.validate()?;
        stream.validate_context(self.context)?;
        if !self.launched
            || !self
                .last
                .as_ref()
                .is_some_and(|s| Rc::ptr_eq(s, &stream.inner))
            || !Rc::ptr_eq(&stream.inner, &done.stream)
            || done.sequence < self.last_sequence
        {
            return Err(Error::InvalidQwenShape);
        }
        self.resources_after_stream_drain(done)?;
        let r = self.resources.as_ref().ok_or(Error::ContextPoisoned)?;
        let rows = r.native_head_rows()?.completed_logits()?;
        let geometry = r.verifier_journal().geometry();
        if rows.len() != r.native_head_rows()?.rows() * geometry.vocabulary * 4 {
            return Err(Error::InvalidQwenShape);
        }
        r.verifier_journal().validate_completed_logits(
            stream,
            rows,
            rows.len() / (geometry.vocabulary * 4),
        )?;
        self.resources
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .native_head_rows_mut()?
            .finish_same_stream(stream, sampling)
    }
}

impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>>
    OriginalGpuGraph<'ctx, R>
{
    pub(crate) fn verifier_uses_ple(&self) -> Result<bool> {
        self.validate()?;
        Ok(self
            .resources
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .verifier_journal()
            .has_ple())
    }
    pub(crate) fn verifier_begin_window(
        &self,
        bank: &crate::OriginalVerifyBank<'ctx>,
    ) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        let r = self.resources.as_ref().ok_or(Error::ContextPoisoned)?;
        r.verifier_journal().validate_bank(bank)?;
        r.verifier_qsa().begin_window(bank)
    }
    pub(crate) fn verifier_complete_commit(
        &self,
        bank: &crate::OriginalVerifyBank<'ctx>,
    ) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        let r = self.resources.as_ref().ok_or(Error::ContextPoisoned)?;
        r.verifier_journal().validate_bank(bank)?;
        r.verifier_qsa().complete_commit(bank)
    }
    pub(crate) fn verifier_abandon_after_drain(&mut self) -> Result<()> {
        let r = self.resources_after_wait()?;
        r.verifier_qsa().abandon_after_drain();
        Ok(())
    }
}
