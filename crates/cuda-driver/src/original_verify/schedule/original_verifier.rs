//! Run and commit entry points of OriginalVerifier: run executes the cached window graph with the CPU/GPU split,
//! commit stages the accepted rows and launches the commit graph, asynchronously or drained.

use super::{
    Error, NativeHeadSampling, OriginalGpuStream, OriginalNativeHeadGraphResources, OriginalVerifier,
    OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyGraphResources, OriginalVerifyWindowResult,
    OriginalVerifyWindowTokens, Result, combine, commit_sync_forced,
};

impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalVerifier<'ctx, R> {
    /// Cached real all-T graph; CPU/GPU split and mapped flag rings match Original.
    /// Callback must finish actual expert/source work before returning. An error
    /// releases every wait and drains both streams before preserving that primary.
    pub fn run(
        &mut self,
        window: OriginalVerifyWindowTokens<'_>,
        sampling: NativeHeadSampling<'_, 'ctx>,
        mut pool: impl FnMut(
            OriginalVerifyCpuRows<'_>,
            &mut OriginalVerifyCpuSink<'_, 'ctx>,
            &mut OriginalGpuStream<'ctx>,
        ) -> Result<()>,
    ) -> Result<OriginalVerifyWindowResult> {
        let OriginalVerifyWindowTokens { tokens, position, ple } = window;
        self.check_run_inputs(tokens, position, ple, sampling.position)?;
        let t = tokens.len();
        let generation = self.stage_window(tokens, position, ple)?;
        let operation =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_window(t, sampling, &mut pool)));
        if let Some(r) = &self.registration {
            r.end_window()
        }
        self.settle_window(operation, (t, position, generation))
    }
    /// n_keep is meaningful only after the actual preceding window completes.
    /// Root prepares all genuine accepted-prefix publication permits AFTER this
    /// commit completion; this controller does not forge session capabilities.
    pub fn commit(&mut self, n_keep: usize, async_commit: bool) -> Result<()> {
        if self.failed || self.active || !self.window_ready {
            return Err(Error::InvalidQwenShape);
        }
        let span_commit = crate::host_profile::span("drv.commit_enqueue");
        self.bank.as_mut().ok_or(Error::ContextPoisoned)?.stage_commit(n_keep)?;
        let operation = self.commit_after_stage(async_commit);
        drop(span_commit);
        if let Err(primary) = operation {
            self.failed = true;
            return combine(Err(primary), self.abort_gpu_waits("verifier.commit", "the commit graph failed"));
        }
        Ok(())
    }

    /// The commit graph launch after the bank staged `n_keep`: asynchronous with an event, or drained and completed.
    fn commit_after_stage(&mut self, async_commit: bool) -> Result<()> {
        self.commit
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .enqueue(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
        self.window_ready = false;
        let forced = commit_sync_forced();
        if async_commit && !forced {
            self.event
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .record(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
            self.commit_pending = true;
            Ok(())
        } else {
            self.complete_commit_sync()
        }
    }

    fn complete_commit_sync(&mut self) -> Result<()> {
        let receipt = self.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize_with_receipt()?;
        self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_stream_drain(&receipt)?;
        self.commit.as_ref().ok_or(Error::ContextPoisoned)?.verifier_complete_commit(self.bank()?)?;
        self.commits = self.commits.checked_add(1).ok_or(Error::InvalidSize)?;
        Ok(())
    }
}
