//! Post-run lifecycle of OriginalVerifier: pending commit wait, discarding a window for a retry, access to the
//! completed window, committed GDN and QSA state, diagnostics, and the watchdog release of the GPU waits.

use super::{
    DeviceBuffer, Duration, Error, Instant, OriginalGpuEvent, OriginalNativeHeadGraphResources, OriginalVerifier,
    OriginalVerifyBank, OriginalVerifyDiag, OriginalVerifyGraphResources, OriginalVerifyRow, OriginalVerifyWindow,
    Result, Write, combine, diag,
};

impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalVerifier<'ctx, R> {
    /// The pending asynchronous commit's completion event (generate.cpp: what the next work on the commit's stream
    /// follows), for another stream to wait on the device. `None` when no commit is outstanding.
    pub fn pending_commit_event(&mut self) -> Option<&mut OriginalGpuEvent<'ctx>> {
        if !self.commit_pending || self.failed {
            return None;
        }
        self.event.as_mut()
    }
    pub fn wait_commit(&mut self) -> Result<()> {
        if !self.commit_pending {
            return Ok(());
        }
        let _span_wait = crate::host_profile::span("drv.commit_event_wait");
        let operation = self.complete_pending_commit();
        self.commit_pending = false;
        if let Err(primary) = operation {
            self.failed = true;
            return combine(
                Err(primary),
                self.abort_gpu_waits("verifier.commit.wait", "the pending commit's wait failed"),
            );
        }
        Ok(())
    }
    /// Waits for the commit event, hands the resources back and counts the commit.
    fn complete_pending_commit(&mut self) -> Result<()> {
        self.event.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;
        self.commit
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .resources_after_event(self.event.as_ref().ok_or(Error::ContextPoisoned)?)?;
        self.commit.as_ref().ok_or(Error::ContextPoisoned)?.verifier_complete_commit(self.bank()?)?;
        self.commits = self.commits.checked_add(1).ok_or(Error::InvalidSize)?;
        Ok(())
    }
    /// Take back a completed window that no commit was enqueued for, so that `run` can stage the same rows again (the
    /// serve loop's NaN guard: the window read as non-finite, both checkpoints were restored, the round starts over).
    /// The GDN canonical state is not written before a commit (the commit graph recomputes it from the journal); the
    /// QSA journal writes back the index state and the PLE history (the window advances it row by row) as they were
    /// when the window began (`discard_window` there, which needs
    /// `OriginalVerifyQsaJournal::set_window_snapshots(true)`). No window outstanding is not an error unless the
    /// verifier already failed or was released (then there is nothing to run the rows on). After an error here the
    /// verifier is failed.
    pub fn discard_window(&mut self) -> Result<()> {
        if self.failed || self.released || self.active || self.commit_pending {
            return Err(Error::InvalidQwenShape);
        }
        if !self.window_ready {
            return Ok(());
        }
        let operation = self.discard_window_resources();
        match operation {
            Ok(()) => {
                self.window_ready = false;
                self.completed_generation = None;
                Ok(())
            }
            Err(primary) => {
                self.failed = true;
                combine(
                    Err(primary),
                    self.abort_gpu_waits("verifier.window.discard", "the refused window could not be taken back"),
                )
            }
        }
    }
    /// The QSA journal writes the window back through the resources of the commit graph.
    fn discard_window_resources(&mut self) -> Result<()> {
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        let resources = self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_wait()?;
        resources.verifier_qsa().discard_window(bank, resources.verifier_journal().ple_buffer())
    }
    /// Original final_R row, minted only after a genuine completed window.
    pub fn final_row(&self, row: usize) -> Result<OriginalVerifyRow<'ctx>> {
        self.require_completed_window()?;
        self.bank()?.completed_row(row)
    }
    pub(super) fn require_completed_window(&self) -> Result<()> {
        if self.failed || self.active || self.completed_generation != Some(self.bank()?.generation) {
            return Err(Error::InvalidQwenShape);
        }
        self.bank()?.staged_window()?;
        Ok(())
    }
    /// Same actual device R/tok retained by the completed verifier graph; no
    /// caller-generated boolean or captured-only graph can mint this handoff.
    pub fn completed_window(&self) -> Result<OriginalVerifyWindow<'ctx>> {
        self.require_completed_window()?;
        let b = self.bank()?;
        Ok(OriginalVerifyWindow {
            physical: b.physical.clone(),
            generation: b.generation,
            rows: b.staged.t,
            position: b.staged.position,
            sampled_ids: self.completed_ids,
        })
    }
    pub fn accepted_tokens(&mut self) -> Result<&[i32]> {
        if self.active || self.failed || self.window_ready {
            return Err(Error::InvalidQwenShape);
        }
        self.wait_commit()?;
        if self.commits == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let b = self.bank()?;
        Ok(&b.staged.tokens[..b.staged_keep()?])
    }
    pub fn with_committed_gdn<T>(
        &mut self,
        layer: usize,
        consume: impl FnOnce(&[f32], &[f32]) -> Result<T>,
    ) -> Result<T> {
        if self.active || self.failed || self.window_ready {
            return Err(Error::InvalidQwenShape);
        }
        self.wait_commit()?;
        if self.commits == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let commit = self.commit.as_mut().ok_or(Error::InvalidQwenShape)?;
        let resources = commit.resources_after_wait()?;
        resources.verifier_journal().canonical.with_layer(layer, consume)
    }
    pub fn with_committed_qsa<R0>(
        &mut self,
        layer: usize,
        consume: impl FnOnce(&mut crate::OriginalQsaResidentIndex<'ctx>) -> Result<R0>,
    ) -> Result<R0> {
        if self.active || self.failed || self.window_ready {
            return Err(Error::InvalidQwenShape);
        }
        self.wait_commit()?;
        if self.commits == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let commit = self.commit.as_mut().ok_or(Error::InvalidQwenShape)?;
        let resources = commit.resources_after_wait()?;
        resources.verifier_qsa().with_committed_index(layer, consume)
    }
    /// The committed QSA index checkpoints (one per QSA layer) of `with_committed_qsa(l, |i| i.checkpoint(ws))`, taken
    /// in one batch after the commit event (no context-wide synchronize per layer).
    pub fn checkpoint_committed_qsa_all(
        &mut self,
        ws: &mut crate::NativeBatchWorkspace<'ctx>,
    ) -> Result<Vec<crate::OriginalQsaIndexCheckpoint<'ctx>>> {
        if self.active || self.failed || self.window_ready {
            return Err(Error::InvalidQwenShape);
        }
        self.wait_commit()?;
        if self.commits == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let commit = self.commit.as_mut().ok_or(Error::InvalidQwenShape)?;
        let resources = commit.resources_after_wait()?;
        resources.verifier_qsa().checkpoint_committed_all(ws)
    }
    /// The watchdog's view of this verifier's window (issue #31 `Verifier::diag`). `None` once closed.
    pub fn diag(&self) -> Option<OriginalVerifyDiag> {
        self.registration.as_ref().map(diag::Registration::snapshot)
    }
    pub fn write_diag(&self, f: &mut (impl Write + ?Sized)) -> std::io::Result<()> {
        match self.diag() {
            Some(d) => d.write_to(f),
            None => Ok(()),
        }
    }
    /// True once a release ran: every later window is refused.
    pub fn is_released(&self) -> bool {
        self.released || self.registration.as_ref().is_some_and(diag::Registration::is_released)
    }
    /// #267 `release_gpu_waits(timeout_ms)` on the owner thread: raise every flag the window's spin
    /// kernels wait on past any ring so a window the GPU cannot finish drains, then wait up to
    /// `timeout` for both streams. `Ok(true)` when they finished. This verifier then refuses every
    /// later window (the window ran on whatever the flags guarded). A watchdog THREAD uses
    /// `original_verify_release_live`, which needs no driver call.
    pub fn release_gpu_waits(&mut self, timeout: Duration) -> Result<bool> {
        self.released = true;
        if let Some(r) = &self.registration {
            r.mark_released()
        }
        let mut result = self.bank.as_mut().map_or(Ok(()), OriginalVerifyBank::release_gpu_waits);
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let start = Instant::now();
        let mut drained = true;
        for stream in [self.compute.as_ref(), self.copy.as_ref()].into_iter().flatten() {
            loop {
                match stream.query() {
                    Ok(true) => break,
                    Ok(false) => {
                        if start.elapsed() > timeout {
                            drained = false;
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    Err(error) => {
                        result = combine(result, Err(error));
                        drained = false;
                        break;
                    }
                }
            }
        }
        result.map(|()| drained)
    }
    /// `LELEKA_VERIFY_PROFILE=1` GPU stage times of the windows since the last call, as one line;
    /// empty when the profile is off or nothing was measured.
    pub fn profile_report(&mut self) -> String {
        self.profile.report()
    }
    /// The completed window whose head logits may be read: a genuine `run` of the CURRENT staged
    /// generation. A graph that was only captured (or one superseded by a newer stage) never qualifies.
    pub(super) fn with_completed_logits<T>(
        &self,
        read: impl FnOnce(&DeviceBuffer<'ctx>, usize, usize, usize) -> Result<T>,
    ) -> Result<T> {
        self.require_completed_window()?;
        let bank = self.bank()?;
        let t = bank.staged.t;
        let vocabulary = bank.geometry().vocabulary;
        let logits = self
            .window
            .get(t.wrapping_sub(1))
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidQwenShape)?
            .verifier_completed_logits()?;
        if logits.len() != t.checked_mul(vocabulary).and_then(|n| n.checked_mul(4)).ok_or(Error::InvalidSize)? {
            return Err(Error::InvalidQwenShape);
        }
        read(logits, t, vocabulary, bank.staged.position)
    }
}
