//! Closed mutable head access ONLY after real graph launch and same-stream drain.
//! Child of original_gpu_schedule; uses its actual private graph/stream owners.
use super::{Error, OriginalGpuGraph, OriginalGpuStream, Rc, Result};
use crate::{
    DeviceBuffer, NativeHeadSampling, NativeHeadSelection, OriginalNativeHead, OriginalNativeHeadGraphResources,
};
impl<'ctx, R: OriginalNativeHeadGraphResources<'ctx>> OriginalGpuGraph<'ctx, R> {
    pub fn validate_native_head(&self, head: &OriginalNativeHead<'ctx>) -> Result<()> {
        self.validate()?;
        head.validate_context(self.context)?;
        if !self.resources.as_ref().ok_or(Error::ContextPoisoned)?.native_head_rows()?.belongs_to(head) {
            return Err(Error::ContextMismatch);
        }
        Ok(())
    }
    pub fn native_head_after_launch(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
    ) -> Result<NativeHeadSelection> {
        self.check_head_launched_on(stream)?;
        self.drain_head_stream(stream)?;
        self.resources
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .native_head_rows_mut()?
            .finish_same_stream(stream, sampling)
    }
    fn check_head_launched_on(&self, stream: &OriginalGpuStream<'ctx>) -> Result<()> {
        self.validate()?;
        stream.validate_context(self.context)?;
        // A captured but never replayed graph does not contain completed logits.
        if !self.launched || !self.last.as_ref().is_some_and(|s| Rc::ptr_eq(s, &stream.inner)) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn drain_head_stream(&mut self, stream: &mut OriginalGpuStream<'ctx>) -> Result<()> {
        let receipt = stream.synchronize_with_receipt()?;
        if !Rc::ptr_eq(&receipt.stream, &stream.inner) || receipt.sequence < self.last_sequence {
            return Err(Error::ContextMismatch);
        }
        // Same validated graph retirement rules as the shared schedule receipt.
        self.resources_after_stream_drain(&receipt)?;
        Ok(())
    }
    /// Diagnostic full logits only after an actual current head result. Callback
    /// borrows the real whole buffer until return; it cannot mutate graph resources.
    pub fn native_head_after_launch_with_logits<T>(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
        consume: impl FnOnce(NativeHeadSelection, &DeviceBuffer<'ctx>) -> Result<T>,
    ) -> Result<T> {
        let selection = self.native_head_after_launch(stream, sampling)?;
        let logits = self.resources.as_ref().ok_or(Error::ContextPoisoned)?.native_head_rows()?.completed_logits()?;
        consume(selection, logits)
    }
}

impl OriginalGpuStream<'_> {
    /// Private real stream identity for Original's per-device/per-stream sampler
    /// cache. Never exposed as a public completion or session certificate.
    pub(crate) fn native_head_stream_key(&self) -> Result<usize> {
        self.inner.validate()
    }
}
