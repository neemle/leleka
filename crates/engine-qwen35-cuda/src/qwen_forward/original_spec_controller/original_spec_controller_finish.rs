//! The end of a speculative round and of a request: `finish_round` runs after the committed tokens were emitted
//! (drafts the next window, joins adaptive work, drains the verified owner) and `finish_request` waits the last
//! commit. EOS and length skip drafting; a later draft error never un-commits what was already emitted.

use super::{
    CommittedRound, DraftBatch, Error, OriginalSpecController, OriginalSpecEngine, Result, RoundFacts, SpecResult,
    combine_round,
};

impl OriginalSpecController {
    /// Call AFTER the committed tokens have been emitted. Exactly like serve,
    /// EOS/length skip drafting; a later draft error never pretends the already
    /// committed/emitted prefix disappeared. Pending work always joins and the
    /// complete verified owner always drains, including error/cancel paths.
    /// round_ms is measured by Root across verify+commit+emit+draft+adaptive join.
    pub(crate) fn finish_round<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        mut round: CommittedRound<E::Verified, E::AdaptiveWork>,
        round_ms: impl FnOnce() -> f64,
        cancel: impl FnMut() -> bool,
    ) -> SpecResult<()> {
        let facts = RoundFacts::of(&round);
        let admission = self.round_admission(&round);
        // Original serve checks the completed adaptive refill before drafted.
        // Earlier authority/bookkeeping refusals still preserve their primary.
        let draft_stage_admitted = admission.is_ok() && round.bookkeeping_error.is_none();
        let result: SpecResult<Option<DraftBatch>> = match admission {
            Err(e) => Err(e.into()),
            Ok(()) => self.draft_after_round(engine, &round),
        };
        let join = match round.work.take() {
            Some(work) => engine.join_adaptation(work),
            None => Err(Error::IdentityMismatch),
        };
        let drain = engine.drain_verified(round.verified);
        let result = combine_round(result, join, drain, draft_stage_admitted);
        match result {
            Err(e) => {
                self.fail_request();
                Err(e)
            }
            Ok(next) => self.adopt_draft(&facts, next, round_ms, cancel),
        }
    }
    /// Original wait_commit occurs before any session checkpoint/reuse reads.
    pub(crate) fn finish_request<E: OriginalSpecEngine>(&mut self, engine: &mut E) -> Result<()> {
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        if r.pending_draft {
            return Err(Error::IdentityMismatch);
        }
        if let Err(e) = engine.wait_commit() {
            self.failed = true;
            return Err(e);
        }
        self.request.as_mut().ok_or(Error::IdentityMismatch)?.finished = true;
        Ok(())
    }
}
