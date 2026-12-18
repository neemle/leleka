//! Child of original_gpu_schedule: consume a real post-window drain without an
//! extra compute fence. Capture-only graphs never authorize head readback.
use super::{Error, OriginalGpuGraph, OriginalGpuStream, OriginalStreamDrained, Rc, Result};
use crate::original_verify::OriginalVerifyGraphResources;
use crate::{NativeHeadSampling, NativeHeadSelection, OriginalNativeHeadGraphResources};
impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalGpuGraph<'ctx, R> {
    pub fn verifier_head_after_drain(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        done: &OriginalStreamDrained<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
    ) -> Result<NativeHeadSelection> {
        self.check_verifier_drained(stream, done)?;
        self.resources_after_stream_drain(done)?;
        self.validate_verifier_logits(stream)?;
        self.resources
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .native_head_rows_mut()?
            .finish_same_stream(stream, sampling)
    }
    fn check_verifier_drained(
        &self,
        stream: &OriginalGpuStream<'ctx>,
        done: &OriginalStreamDrained<'ctx>,
    ) -> Result<()> {
        self.validate()?;
        stream.validate_context(self.context)?;
        if !self.launched
            || !self.last.as_ref().is_some_and(|s| Rc::ptr_eq(s, &stream.inner))
            || !Rc::ptr_eq(&stream.inner, &done.stream)
            || done.sequence < self.last_sequence
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// The finite check of the whole head output. With `LELEKA_SM120_ACCEPT_ON_DEVICE` the graph recorded the scan
    /// and stored its verdict in a mapped word: only that word is read here. Otherwise the literal scan runs after
    /// the drain. Either way it raises the same error, before the window is completed and before any commit.
    fn validate_verifier_logits(&self, stream: &mut OriginalGpuStream<'ctx>) -> Result<()> {
        let r = self.resources.as_ref().ok_or(Error::ContextPoisoned)?;
        let head = r.native_head_rows()?;
        crate::original_verify::finite_verdict::post_drain_check(
            head.finite_verdict_in_graph(),
            || {
                let rows = head.completed_logits()?;
                let geometry = r.verifier_journal().geometry();
                if rows.len() != head.rows() * geometry.vocabulary * 4 {
                    return Err(Error::InvalidQwenShape);
                }
                r.verifier_journal().validate_completed_logits(stream, rows, rows.len() / (geometry.vocabulary * 4))
            },
            || head.read_finite_verdict(),
        )
    }
}

impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalGpuGraph<'ctx, R> {
    pub(crate) fn verifier_uses_ple(&self) -> Result<bool> {
        self.validate()?;
        Ok(self.resources.as_ref().ok_or(Error::ContextPoisoned)?.verifier_journal().has_ple())
    }
    /// Whether the journal behind this graph was armed for the per-window snapshots a window take-back needs. A read
    /// of that switch only: it waits for nothing, so the route of a take-back cannot itself touch the device.
    pub(crate) fn verifier_window_snapshots_armed(&self) -> Result<bool> {
        self.validate()?;
        Ok(self.resources.as_ref().ok_or(Error::ContextPoisoned)?.verifier_qsa().window_snapshots_armed())
    }
    pub(crate) fn verifier_begin_window(&self, bank: &crate::OriginalVerifyBank<'ctx>) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        let r = self.resources.as_ref().ok_or(Error::ContextPoisoned)?;
        r.verifier_journal().validate_bank(bank)?;
        r.verifier_qsa().begin_window(bank)?;
        // the window advances the PLE history row by row and only the commit graph sets it from the kept row's
        // snapshot: the NaN guard's undo (`OriginalVerifyQsaJournal::discard_window`) needs it as it stood before the
        // window (no-op unless the snapshots are on)
        if let Some(ple) = r.verifier_journal().ple_buffer() {
            r.verifier_qsa().snapshot_ple(ple)?;
        }
        Ok(())
    }
    pub(crate) fn verifier_complete_commit(&self, bank: &crate::OriginalVerifyBank<'ctx>) -> Result<()> {
        self.validate()?;
        if self.launched {
            return Err(Error::InvalidQwenShape);
        }
        let r = self.resources.as_ref().ok_or(Error::ContextPoisoned)?;
        r.verifier_journal().validate_bank(bank)?;
        r.verifier_qsa().complete_commit(bank)
    }
    /// No launch of this graph is outstanding (`park` waited them all): the precondition of a re-arm.
    pub(crate) fn verifier_is_idle(&self) -> bool {
        !self.launched
    }
    pub(crate) fn verifier_abandon_after_drain(&mut self) -> Result<()> {
        let r = self.resources_after_wait()?;
        r.verifier_qsa().abandon_after_drain();
        Ok(())
    }
    /// Whole completed head logits of the LAST launched window, for the
    /// measurement/diagnostic readout only. A graph that was captured but never
    /// replayed, or one whose launch has not been drained, has no completed
    /// logits and is refused (`last` is set only by `enqueue`).
    pub(crate) fn verifier_completed_logits(&self) -> Result<&crate::DeviceBuffer<'ctx>> {
        self.validate()?;
        if self.launched || self.last.is_none() || self.last_sequence == 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.resources.as_ref().ok_or(Error::ContextPoisoned)?.native_head_rows()?.completed_logits()
    }
}
