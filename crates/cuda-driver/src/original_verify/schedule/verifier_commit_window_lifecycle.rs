//! Post-run lifecycle of OriginalVerifier: pending commit wait, discarding a window for a retry, access to the
//! completed window, committed GDN and QSA state, diagnostics, and the watchdog release of the GPU waits.

use super::{
    DeviceBuffer, Duration, Error, Instant, OriginalGpuEvent, OriginalNativeHeadGraphResources, OriginalVerifier,
    OriginalVerifyBank, OriginalVerifyDiag, OriginalVerifyGraphResources, OriginalVerifyRow, OriginalVerifyWindow,
    Result, Write, combine, diag,
};

/// What taking a completed window back owes the device. `Undo` puts the journal back exactly as it stood when the
/// window began, which is what the NaN guard's rerun needs and the only caller that arms the snapshots for it.
/// `Abandon` lets go of a window this verifier cannot put back: the journal is abandoned host-side, the same state
/// the close's abandon leaves, and no GPU leg runs. That leg is the only one that can poison a healthy context, and
/// a window that drained with no commit outstanding leaves nothing on the device uncertain (STRA-507). `Refuse` is
/// a verifier that must not be asked at all; `Nothing` is one that holds no window.
#[derive(Clone, Copy, Debug, PartialEq)]
enum TakeBack {
    Refuse,
    Nothing,
    Undo,
    Abandon,
}

fn take_back(
    failed: bool,
    released: bool,
    active: bool,
    commit_pending: bool,
    window_ready: bool,
    armed: bool,
) -> TakeBack {
    if failed || released || active || commit_pending {
        TakeBack::Refuse
    } else if !window_ready {
        TakeBack::Nothing
    } else if armed {
        TakeBack::Undo
    } else {
        TakeBack::Abandon
    }
}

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
    /// verifier already failed or was released (then there is nothing to run the rows on). A verifier that was never
    /// armed for those snapshots cannot put the window back and lets go of it instead (`take_back`, STRA-507). After a
    /// take-back that failed on the device the verifier is failed.
    pub fn discard_window(&mut self) -> Result<()> {
        let route = take_back(
            self.failed,
            self.released,
            self.active,
            self.commit_pending,
            self.window_ready,
            self.window_snapshots_armed(),
        );
        match route {
            TakeBack::Refuse => Err(Error::InvalidQwenShape),
            TakeBack::Nothing => Ok(()),
            TakeBack::Undo => self.undo_window(),
            TakeBack::Abandon => self.abandon_window(),
        }
    }
    /// The NaN guard's take-back: the journal stands again exactly where it did when the window began, so the same
    /// rows can be run again. A failure there is a device state this verifier cannot account for: the waits are
    /// released and the graphs abandoned, as before.
    fn undo_window(&mut self) -> Result<()> {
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
    /// The take-back of a window this verifier was never armed to undo: the journal is abandoned host-side, the
    /// window stops being outstanding, and the device is not touched. STRA-507 reached exactly this shape: the
    /// cancelled round asked for a take-back the journal could not perform, the refusal ran the GPU abandon leg,
    /// and that leg poisoned the context every later request then refused on. The refusal is said, not swallowed.
    fn abandon_window(&mut self) -> Result<()> {
        let operation = self.commit.as_mut().ok_or(Error::ContextPoisoned)?.verifier_abandon_after_drain();
        if let Err(primary) = operation {
            self.failed = true;
            return combine(
                Err(primary),
                self.abort_gpu_waits("verifier.window.discard", "the window could not be abandoned off the device"),
            );
        }
        eprintln!(
            "leleka-serve verifier window: the completed window was abandoned, not put back (the per-window \
             snapshots are off: LELEKA_ORIGINAL_SERVE_NAN_GUARD=off) outstanding={}",
            self.outstanding().text()
        );
        self.window_ready = false;
        self.completed_generation = None;
        Ok(())
    }
    /// Whether this verifier can put a window back at all: the undo writes the index images and the PLE history
    /// back from the snapshots taken when the window began, and those are only taken for the NaN guard.
    fn window_snapshots_armed(&self) -> bool {
        self.commit.as_ref().is_some_and(|graph| graph.verifier_window_snapshots_armed().unwrap_or(false))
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

#[cfg(test)]
mod take_back_tests {
    use super::TakeBack::{Abandon, Nothing, Refuse, Undo};
    use super::take_back;

    /// STRA-507, the shape the 5090 acceptance reached: the cancelled round's window ran and drained, nothing was
    /// committed for it, and the per-window snapshots were never armed (the NaN guard is off in the shipped profile).
    /// The verifier lets go of the window without the GPU abandon leg, which is the only leg that can poison a
    /// healthy context: the refusal of our own shape check must not be the end of every later request.
    #[test]
    fn a_window_that_cannot_be_put_back_is_let_go_without_touching_the_device() {
        assert_eq!(take_back(false, false, false, false, true, false), Abandon);
    }

    /// The NaN guard's retry is the other half, and it is unchanged: it arms the snapshots it needs, so the journal
    /// is put back exactly and the same rows can be run again.
    #[test]
    fn the_nan_guard_rerun_still_puts_the_journal_back_exactly() {
        assert_eq!(take_back(false, false, false, false, true, true), Undo);
    }

    /// A verifier that already failed on the device, is mid-window, has a commit outstanding, or was released by the
    /// watchdog is never routed to the abandon: the device state there is genuinely uncertain.
    #[test]
    fn a_verifier_that_must_not_be_asked_is_refused_before_the_snapshot_question() {
        for armed in [false, true] {
            assert_eq!(take_back(true, false, false, false, true, armed), Refuse, "already failed");
            assert_eq!(take_back(false, true, false, false, true, armed), Refuse, "released");
            assert_eq!(take_back(false, false, true, false, true, armed), Refuse, "mid-window");
            assert_eq!(take_back(false, false, false, true, true, armed), Refuse, "commit outstanding");
        }
    }

    /// A round that committed its window leaves nothing to take back, and that is not an error.
    #[test]
    fn a_round_that_committed_its_window_leaves_nothing_to_take_back() {
        assert_eq!(take_back(false, false, false, false, false, false), Nothing);
        assert_eq!(take_back(false, false, false, false, false, true), Nothing);
    }

    /// Every route is decided by the state alone: the same state never routes two ways, so a cancelled round cannot
    /// reach the poison-capable leg by accident.
    #[test]
    fn the_route_is_the_state_and_nothing_else() {
        let (mut refuse, mut nothing, mut undo, mut abandon) = (0, 0, 0, 0);
        for bits in 0..64u32 {
            let b = |i: u32| bits & (1u32 << i) != 0;
            match take_back(b(0), b(1), b(2), b(3), b(4), b(5)) {
                Refuse => refuse += 1,
                Nothing => nothing += 1,
                Undo => undo += 1,
                Abandon => abandon += 1,
            }
        }
        assert_eq!((refuse, nothing, undo, abandon), (60, 2, 1, 1), "every state routes exactly one way");
    }
}
