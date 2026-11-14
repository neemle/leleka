//! Actual normalized K/V arena loans; original snapshot/quantize/readback unchanged.
use super::{CompletedQsaKvAppend, Error, NativeBatchWorkspace, QsaKvSnapshot, QsaPromptKv, QsaPromptStage, Result};
impl<'ctx> QsaPromptKv<'ctx> {
    pub(crate) fn append_original_arena(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut QsaPromptStage<'ctx>,
        prior: &QsaKvSnapshot,
        inputs: &crate::qsa_prompt_index::OriginalQsaDeviceSelection<'_, '_, '_, 'ctx>,
    ) -> Result<CompletedQsaKvAppend> {
        let t = inputs.rows();
        if inputs.first_position() != prior.next_position() {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_snapshot(prior)?;
        stage.validate(self.context)?;
        workspace.validate_context(self.context)?;
        Self::check_rows(prior, t, 8192)?;
        let (kh, vh) = inputs.kv_spans(self.context)?;
        self.reject_original_spans((workspace, stage), (kh, vh), t * 512 * 4)?;
        let addresses = (kh.qwen_address(), vh.qwen_address(), t);
        let (pages, end) = self.append_pages((workspace, stage), prior, addresses, true)?;
        Ok(self.publish_append(stage, prior, (pages, end), t))
    }

    /// K and V must not alias the pools, the resolver, the stage or the workspace.
    fn reject_original_spans(
        &self,
        (workspace, stage): (&NativeBatchWorkspace<'ctx>, &QsaPromptStage<'ctx>),
        (kh, vh): (crate::ffi::BufferHandle, crate::ffi::BufferHandle),
        bytes: usize,
    ) -> Result<()> {
        self.reject_original_span(kh, bytes)?;
        self.reject_original_span(vh, bytes)?;
        stage.reject_original_span(kh, bytes)?;
        stage.reject_original_span(vh, bytes)?;
        workspace.reject_alias(kh, bytes)?;
        workspace.reject_alias(vh, bytes)
    }

    pub(crate) fn reject_original_span(&self, h: crate::ffi::BufferHandle, n: usize) -> Result<()> {
        for b in self.pools.buffers.iter().flatten().chain(self.pools.table.iter()) {
            if h.overlaps(n, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.resolver.as_ref().ok_or(Error::ContextPoisoned)?.reject_original_span(h, n)
    }
}
impl QsaPromptStage<'_> {
    pub(crate) fn reject_original_span(&self, h: crate::ffi::BufferHandle, n: usize) -> Result<()> {
        for b in self.pools.buffers.iter().flatten().chain(self.pools.table.iter()).chain(self.status.iter()) {
            if h.overlaps(n, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
}
