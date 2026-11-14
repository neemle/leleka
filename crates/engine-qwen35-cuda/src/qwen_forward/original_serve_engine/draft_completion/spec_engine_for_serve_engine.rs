//! Implements `OriginalSpecEngine` for `OriginalServeEngine`: the engine side of a speculative round, as the
//! speculative controller sees it. Separate from `draft_completion`, which holds the draft logic it calls.

use super::{Error, OriginalServeEngine, OriginalServePort, OriginalSpecEngine, Rc, Result, ServedWindow};

impl<P: OriginalServePort> OriginalSpecEngine for OriginalServeEngine<P> {
    type Verified = ServedWindow<P::Window>;
    type TargetCheckpoint = P::TargetCheckpoint;
    type DraftCheckpoint = P::DraftCheckpoint;
    type AdaptiveWork = P::Adaptive;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        self.usable()?;
        if self.commit_pending {
            return Err(Error::IdentityMismatch);
        }
        self.port.validate_current(consumed, input, position)
    }
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint> {
        self.usable()?;
        // The controller checkpoints right after validate_current; the previous
        // commit event must already have been waited (see `apply_pending`).
        if self.commit_pending {
            return Err(Error::IdentityMismatch);
        }
        self.port.checkpoint_target()
    }
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint> {
        self.usable()?;
        if self.commit_pending {
            return Err(Error::IdentityMismatch);
        }
        self.port.checkpoint_draft()
    }
    fn restore_target(&mut self, checkpoint: &Self::TargetCheckpoint) -> Result<()> {
        // A rollback never depends on engine health: it fences, then restores.
        let settled = if self.commit_pending {
            self.commit_pending = false;
            self.port.wait_commit()
        } else {
            Ok(())
        };
        let restored = self.port.restore_target(checkpoint);
        self.after_restore();
        if settled.is_err() || restored.is_err() {
            self.poisoned = true;
        }
        settled.and(restored)
    }
    fn restore_draft(&mut self, checkpoint: &Self::DraftCheckpoint) -> Result<()> {
        let restored = self.port.restore_draft(checkpoint);
        self.after_restore();
        if restored.is_err() {
            self.poisoned = true;
        }
        restored
    }
    fn apply_pending(&mut self) -> Result<()> {
        self.usable()?;
        // Round-start session reads (and the adaptive refill) need the prior commit.
        self.settle_commit()?;
        self.port.apply_pending()
    }
    fn verify(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Self::Verified> {
        self.usable()?;
        self.admit_verify(inputs, consumed)?;
        let window = self.port.run_window(position, inputs, consumed)?;
        // From here a window exists: any refusal below still has to drain it.
        let outputs = match self.checked_outputs(&window, position, inputs) {
            Ok(o) => o,
            Err(e) => {
                if self.port.drain_window(window).is_err() {
                    self.poisoned = true;
                }
                return Err(e);
            }
        };
        self.register_window(window, position, inputs, outputs)
    }
    fn validate_verified(&self, verified: &Self::Verified, position: i64, inputs: &[i32]) -> Result<()> {
        self.usable()?;
        self.window_ok(verified)?;
        if verified.position != position || inputs != &verified.inputs[..verified.t] {
            return Err(Error::IdentityMismatch);
        }
        self.port.validate_window(&verified.window, position, inputs)
    }
    fn outputs<'a>(&self, verified: &'a Self::Verified) -> &'a [i32] {
        &verified.outputs[..verified.t]
    }
    fn commit_verified(&mut self, verified: &mut Self::Verified, input_rows: usize) -> Result<()> {
        self.usable()?;
        self.window_ok(verified)?;
        if verified.committed.is_some() || self.commit_pending || input_rows == 0 || input_rows > verified.t {
            return Err(Error::IdentityMismatch);
        }
        // Only the accepted prefix is publishable: row k+1's input must equal output k.
        if (1..input_rows).any(|k| verified.inputs[k] != verified.outputs[k - 1]) {
            return Err(Error::IdentityMismatch);
        }
        // The commit event is outstanding from the moment it is enqueued, even if
        // the enqueue itself reports uncertainty.
        self.commit_pending = true;
        if let Err(e) = self.port.commit_window(&mut verified.window, input_rows) {
            self.poisoned = true;
            return Err(e);
        }
        verified.committed = Some(input_rows);
        Ok(())
    }
    fn discard_window(&mut self) -> Result<()> {
        // after the drain of the refused window, before the checkpoints' round starts again: no window may be
        // alive, no commit outstanding
        if self.live_windows != 0 || self.commit_pending {
            return Err(Error::IdentityMismatch);
        }
        let discarded = self.port.discard_window();
        if discarded.is_err() {
            self.poisoned = true;
        }
        discarded
    }
    fn drain_verified(&mut self, verified: Self::Verified) -> Result<()> {
        if !Rc::ptr_eq(&self.owner, &verified.owner) {
            return Err(Error::IdentityMismatch);
        }
        self.live_windows = self.live_windows.saturating_sub(1);
        // The draft that depended on the commit event has finished by now: wait
        // the event (publishing the session) and release the window's resources.
        // Both are always attempted; the first failure is the one reported.
        let settled = self.settle_commit();
        let drained = self.port.drain_window(verified.window);
        if drained.is_err() {
            self.poisoned = true;
        }
        settled.and(drained)
    }
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::AdaptiveWork> {
        self.usable()?;
        if self.adaptive_pending {
            return Err(Error::IdentityMismatch);
        }
        let work = self.port.begin_adaptation(next_round)?;
        self.adaptive_pending = true;
        Ok(work)
    }
    fn join_adaptation(&mut self, work: Self::AdaptiveWork) -> Result<()> {
        self.adaptive_pending = false;
        let joined = self.port.join_adaptation(work);
        if joined.is_err() {
            self.poisoned = true;
        }
        joined
    }
    fn wait_commit(&mut self) -> Result<()> {
        if self.commit_pending { self.settle_commit() } else { Ok(()) }
    }
}
