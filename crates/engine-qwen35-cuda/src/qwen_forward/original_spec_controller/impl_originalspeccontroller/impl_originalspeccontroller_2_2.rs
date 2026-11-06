//! Moved out of the parent module by STRA-338: impl OriginalSpecController (2).

#[allow(unused_imports)]
use super::*;

impl OriginalSpecController {
    pub(crate) fn verify_commit<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        mut cancel: impl FnMut() -> bool,
    ) -> SpecResult<Option<CommittedRound<E::Verified, E::AdaptiveWork>>> {
        if self.failed {
            return Err(Error::IdentityMismatch.into());
        }
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        if r.finished {
            return Ok(None);
        }
        if r.pending_draft {
            return Err(Error::IdentityMismatch.into());
        }
        if cancel() {
            return Err(SpecError::Cancelled);
        }
        engine.validate_current(&r.consumed, r.input, r.position)?;
        let mut plan = self.plan_window()?;
        if !self.fit_window(&mut plan)? {
            return Ok(None);
        }
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let p = r.position;
        let inputs = window_inputs(r, &plan);
        let t = plan.t;
        let next_round = self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        let target = engine.checkpoint_target()?;
        let draft = engine.checkpoint_draft()?;
        let round = Round::<E> { p, t, inputs: &inputs, target: &target, draft: &draft };
        let mut verified = self.verify_window(engine, &round, &mut cancel)?;
        if cancel() {
            let _ = engine.drain_verified(verified);
            return Err(self.abort(engine, &target, &draft, SpecError::Cancelled));
        }
        let mut outputs = [0; MAX_T];
        outputs[..t].copy_from_slice(engine.outputs(&verified));
        let mut accepted = 0;
        while accepted < t - 1 && inputs[accepted + 1] == outputs[accepted] {
            accepted += 1;
        }
        let next = p.checked_add(accepted as i64 + 1).ok_or(Error::Overflow)?;
        super::super::super::original_serve_profile::add("round.T", t as f64);
        super::super::super::original_serve_profile::add("round.acc", accepted as f64);
        if plan.lookup {
            super::super::super::original_serve_profile::add("round.lookupT", t as f64);
        }
        let work = match engine.begin_adaptation(next_round) {
            Ok(v) => v,
            Err(e) => {
                let _ = engine.drain_verified(verified);
                return Err(self.abort(engine, &target, &draft, e.into()));
            }
        };
        if let Err(e) = engine.commit_verified(&mut verified, accepted + 1) {
            let _ = engine.join_adaptation(work);
            let _ = engine.drain_verified(verified);
            return Err(self.abort(engine, &target, &draft, e.into()));
        }
        // Actual prefix commit is now authoritative. Adaptation remains beside
        // draft via a receipt owned by the engine; finish_round joins it. No
        // borrowed stack worker or unobserved async boolean cert is retained.
        let books = self.book_round((&inputs, &outputs), accepted, next, next_round)?;
        // Store the actual pending adaptive owner with the committed receipt.
        Ok(Some(CommittedRound {
            verified,
            outputs,
            emitted: books.emitted,
            t,
            accepted,
            position: p,
            from_lookup: plan.lookup,
            matched: plan.matched,
            timed: books.timed,
            eos: books.eos,
            choice: plan.choice,
            next_position: next,
            round_number: next_round,
            work: Some(work),
            owner: Rc::clone(&self.owner),
            bookkeeping_error: books.bookkeeping_error,
        }))
    }
}
