//! Moved out of the parent module by STRA-338: impl OriginalSpecController (2).

#[allow(unused_imports)]
use super::*;

impl OriginalSpecController {
    pub(crate) fn verify_commit<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        mut cancel: impl FnMut() -> bool,
    ) -> SpecResult<Option<CommittedRound<E::Verified, E::AdaptiveWork>>> {
        if !self.round_ready(engine, &mut cancel)? {
            return Ok(None);
        }
        let mut plan = self.plan_window()?;
        if !self.fit_window(&mut plan)? {
            return Ok(None);
        }
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let (p, inputs) = (r.position, window_inputs(r, &plan));
        let next_round = self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        let target = engine.checkpoint_target()?;
        let draft = engine.checkpoint_draft()?;
        let round = Round::<E> { p, t: plan.t, inputs: &inputs, target: &target, draft: &draft };
        let verified = self.verify_window(engine, &round, &mut cancel)?;
        self.commit_round(engine, &round, (verified, &plan, next_round), &mut cancel)
    }
}
