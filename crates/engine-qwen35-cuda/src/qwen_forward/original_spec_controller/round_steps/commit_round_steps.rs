//! The commit half of `OriginalSpecController::verify_commit`: accept the verified window, commit its prefix and hand
//! the receipt back. The verify half, which comes first, is `verify_round_steps`.

use super::verify_round_steps::{Round, WindowPlan};
use super::{CommittedRound, Error, MAX_T, OriginalSpecController, OriginalSpecEngine, Rc, SpecError, SpecResult};

/// The verified window of a round with the plan it ran under and the number of the round it completes.
pub(super) type Judged<'p, V> = (V, &'p WindowPlan, u64);

/// The window's outputs and how many of its rows the outputs confirm.
fn accepted_prefix<E: OriginalSpecEngine>(
    engine: &E,
    round: &Round<'_, E>,
    verified: &E::Verified,
) -> ([i32; MAX_T], usize) {
    let mut outputs = [0; MAX_T];
    outputs[..round.t].copy_from_slice(engine.outputs(verified));
    let mut accepted = 0;
    while accepted < round.t - 1 && round.inputs[accepted + 1] == outputs[accepted] {
        accepted += 1;
    }
    (outputs, accepted)
}

fn note_round_profile(t: usize, accepted: usize, lookup: bool) {
    super::super::super::original_serve_profile::add("round.T", t as f64);
    super::super::super::original_serve_profile::add("round.acc", accepted as f64);
    if lookup {
        super::super::super::original_serve_profile::add("round.lookupT", t as f64);
    }
}

impl OriginalSpecController {
    /// The window of this round, fitted to the cells that remain; `None`: no cell is left and the request is finished.
    pub(super) fn fitted_plan(&mut self) -> SpecResult<Option<WindowPlan>> {
        let mut plan = self.plan_window()?;
        Ok(self.fit_window(&mut plan)?.then_some(plan))
    }

    /// The round may start: the controller is healthy, the request unfinished and not owing a draft, nothing cancelled,
    /// and the engine stands where the request does. `false`: the request is finished.
    pub(super) fn round_ready<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        cancel: &mut impl FnMut() -> bool,
    ) -> SpecResult<bool> {
        if self.failed {
            return Err(Error::IdentityMismatch.into());
        }
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        if r.finished {
            return Ok(false);
        }
        if r.pending_draft {
            return Err(Error::IdentityMismatch.into());
        }
        if cancel() {
            return Err(SpecError::Cancelled);
        }
        engine.validate_current(&r.consumed, r.input, r.position)?;
        Ok(true)
    }

    /// Commit the accepted prefix of the verified window and hand back the receipt. Every failure drains the window,
    /// joins the adaptation and restores the checkpoints through `abort`.
    pub(super) fn commit_round<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        round: &Round<'_, E>,
        judged: Judged<'_, E::Verified>,
        cancel: &mut impl FnMut() -> bool,
    ) -> SpecResult<Option<CommittedRound<E::Verified, E::AdaptiveWork>>> {
        let (verified, plan, next_round) = judged;
        if cancel() {
            if let Err(error) = engine.drain_verified(verified) {
                // STRA-507: the receipt of the cancelled round could not be drained, and the engine marks itself
                // poisoned on that. The cancel used to swallow it, so the teardown that followed had no trace of it.
                eprintln!("leleka-serve drain after the cancelled round: {error:?}");
            }
            return Err(self.abort(engine, round.target, round.draft, SpecError::Cancelled));
        }
        let (outputs, accepted) = accepted_prefix(engine, round, &verified);
        let next = round.p.checked_add(accepted as i64 + 1).ok_or(Error::Overflow)?;
        note_round_profile(round.t, accepted, plan.lookup);
        let (verified, work) = self.commit_prefix(engine, round, verified, (accepted, next_round))?;
        // Actual prefix commit is now authoritative. Adaptation remains beside draft via a receipt owned by the engine;
        // finish_round joins it. No borrowed stack worker or unobserved async boolean cert is retained.
        let books = self.book_round((round.inputs, &outputs), accepted, next, next_round)?;
        // Store the actual pending adaptive owner with the committed receipt.
        #[rustfmt::skip]
        let receipt = CommittedRound {
            verified, outputs, emitted: books.emitted, t: round.t, accepted, position: round.p,
            from_lookup: plan.lookup, matched: plan.matched, timed: books.timed, eos: books.eos,
            choice: plan.choice, next_position: next, round_number: next_round, work: Some(work),
            owner: Rc::clone(&self.owner), bookkeeping_error: books.bookkeeping_error,
        };
        Ok(Some(receipt))
    }

    /// Start the adaptation beside the commit, then commit the first `accepted + 1` rows.
    fn commit_prefix<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        round: &Round<'_, E>,
        verified: E::Verified,
        progress: (usize, u64),
    ) -> SpecResult<(E::Verified, E::AdaptiveWork)> {
        let (accepted, next_round) = progress;
        let work = match engine.begin_adaptation(next_round) {
            Ok(v) => v,
            Err(e) => {
                let _ = engine.drain_verified(verified);
                return Err(self.abort(engine, round.target, round.draft, e.into()));
            }
        };
        let mut verified = verified;
        if let Err(e) = engine.commit_verified(&mut verified, accepted + 1) {
            let _ = engine.join_adaptation(work);
            let _ = engine.drain_verified(verified);
            return Err(self.abort(engine, round.target, round.draft, e.into()));
        }
        Ok((verified, work))
    }
}
