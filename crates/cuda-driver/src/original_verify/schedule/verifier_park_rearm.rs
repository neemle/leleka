//! Park and re-arm of a recorded verifier (ledger row Q7, `docs/experiments/verify-decode-graph-reuse-handles.md`).
//!
//! `park` ends a request without closing anything: both streams drained, a pending commit waited, every graph
//! quiescent; the graphs, the bank, the streams and the event stay. `rearm` starts the next request over the same
//! recording: it puts back everything a fresh `OriginalVerifier::new` + `record_all` leaves (the counters here, the
//! bank, its flags and mapped staging in `original_verify_rearm.rs`) and overwrites the canonical GDN image and the PLE
//! history with the next request's priors. Any error leaves the verifier failed, so the caller retires the set and
//! records a new one; a partial re-arm is safe for that reason.

use super::{
    Error, OriginalNativeHeadGraphResources, OriginalVerifier, OriginalVerifyGraphResources, OriginalVerifyProfile,
    OriginalVerifyRearm, Result, diag,
};
#[cfg(test)]
use super::{Context, OriginalGraphResources, OriginalVerifyGdnJournal, profile_stamp_words};

impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalVerifier<'ctx, R> {
    /// End of a request: wait a pending commit, drain both streams and retire every graph's launch. The recorded
    /// graphs, the bank, the streams and the event stay; nothing is closed. A verifier that failed, was released or
    /// still has a window outstanding (`active`, or completed but neither committed nor discarded) is refused. An error
    /// of the waits leaves the verifier failed.
    pub fn park(&mut self) -> Result<()> {
        if self.failed || self.released || self.active || self.window_ready {
            return Err(Error::InvalidQwenShape);
        }
        let parked = self.wait_commit().and_then(|()| self.drain_streams()).and_then(|()| self.quiesce_graphs());
        if parked.is_err() {
            self.failed = true;
        }
        parked
    }

    /// Start of the next request over the same recording: the preconditions (parked, nothing outstanding, the QSA
    /// journal quiet), then the bank, the images and the counters. `Err` leaves the verifier unusable when it came
    /// after the first change (the caller retires it); a refused precondition or seed changes nothing.
    pub fn rearm(&mut self, seed: OriginalVerifyRearm<'_>) -> Result<()> {
        seed.check_shapes()?;
        self.require_rearmable()?;
        let applied = self.apply_rearm(&seed);
        if applied.is_err() {
            self.failed = true;
        }
        applied
    }

    fn drain_streams(&mut self) -> Result<()> {
        for stream in [self.compute.as_ref(), self.copy.as_ref()].into_iter().flatten() {
            stream.synchronize()?;
        }
        if let Some(bank) = self.bank.as_mut() {
            bank.release_pcie_sources();
        }
        Ok(())
    }

    /// Every window graph and the commit graph have no launch outstanding.
    fn quiesce_graphs(&mut self) -> Result<()> {
        for graph in self.window.iter_mut().filter_map(Option::as_mut).chain(self.commit.as_mut()) {
            graph.resources_after_wait()?;
        }
        Ok(())
    }

    /// Parked and quiet: nothing in flight or outstanding, not failed or released, the graphs idle, the QSA journal
    /// not armed.
    fn require_rearmable(&mut self) -> Result<()> {
        if self.is_unusable() || self.active || self.window_ready || self.commit_pending {
            return Err(Error::InvalidQwenShape);
        }
        if self.bank.is_none() || self.commit.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if self.window.iter().flatten().chain(self.commit.iter()).any(|g| !g.verifier_is_idle()) {
            return Err(Error::InvalidQwenShape);
        }
        self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_wait()?.verifier_qsa().require_idle()
    }

    /// Failed, or released here or by the watchdog (a released verifier ran a window the GPU never finished).
    fn is_unusable(&self) -> bool {
        self.failed || self.released || self.registration.as_ref().is_some_and(diag::Registration::is_released)
    }

    fn apply_rearm(&mut self, seed: &OriginalVerifyRearm<'_>) -> Result<()> {
        self.bank.as_mut().ok_or(Error::ContextPoisoned)?.rearm()?;
        self.reseed_images(seed)?;
        self.reset_run_counters();
        if let Some(registration) = &self.registration {
            registration.reset_window();
        }
        Ok(())
    }

    /// The canonical GDN image and the PLE history are overwritten in place: every aggregate shares them, so the
    /// commit graph's journal reaches both.
    fn reseed_images(&mut self, seed: &OriginalVerifyRearm<'_>) -> Result<()> {
        let resources = self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_wait()?;
        let journal = resources.verifier_journal();
        journal.canonical.reseed(seed.gdn_states, seed.gdn_histories)?;
        let history = journal.ple_buffer().ok_or(Error::InvalidQwenShape)?;
        history.copy_from_shared(&seed.ple_history_bytes()?)
    }

    /// The counters and completed-window memory of a verifier that has run nothing.
    pub(super) fn reset_run_counters(&mut self) {
        self.windows = 0;
        self.commits = 0;
        self.completed_generation = None;
        self.completed_ids = [0; 8];
        self.profile = OriginalVerifyProfile::default();
    }
}

#[cfg(test)]
#[path = "../../original_verify_schedule/park_rearm_tests.rs"]
mod tests;
