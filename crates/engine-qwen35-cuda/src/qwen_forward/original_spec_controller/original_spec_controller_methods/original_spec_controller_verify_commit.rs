//! `OriginalSpecController::verify_commit`: one round entry point, the verify half then the commit half, with the
//! steps in `verify_round_steps` and `commit_round_steps`.

use super::{CommittedRound, Error, OriginalSpecController, OriginalSpecEngine, Round, SpecResult, window_inputs};

impl OriginalSpecController {
    pub(crate) fn verify_commit<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        mut cancel: impl FnMut() -> bool,
    ) -> SpecResult<Option<CommittedRound<E::Verified, E::AdaptiveWork>>> {
        if !self.round_ready(engine, &mut cancel)? {
            return Ok(None);
        }
        let plan_span = crate::qwen_forward::original_serve_profile::span("round.plan");
        let Some(plan) = self.fitted_plan()? else { return Ok(None) };
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let (p, inputs) = (r.position, window_inputs(r, &plan));
        let next_round = self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        drop(plan_span);
        let checkpoint_span = crate::qwen_forward::original_serve_profile::span("round.checkpoints");
        let target = engine.checkpoint_target()?;
        let draft = engine.checkpoint_draft()?;
        drop(checkpoint_span);
        let round = Round::<E> { p, t: plan.t, inputs: &inputs, target: &target, draft: &draft };
        let verified = self.verify_window(engine, &round, &mut cancel)?;
        self.commit_round(engine, &round, (verified, &plan, next_round), &mut cancel)
    }
}
