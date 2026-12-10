//! What `OriginalSpecController::finish_round` does after a committed round: combine the round facts, trace the
//! adaptive or fixed choice, and prepare the next draft batch. Separate so `finish_round` reads as these steps.

use super::{
    AdaptivePolicy, Choice, CommittedRound, DraftBatch, DraftPlan, DraftPreparation, DraftSampling, Error,
    OriginalSpecController, OriginalSpecEngine, Rc, Request, Result, SpecConfig, SpecError, SpecResult, VerifiedWindow,
};
use crate::qwen_forward::original_spec_adaptive::RoundFlags;
use crate::qwen_forward::original_spec_policy::RoundOutcome;

/// The round's final result from the draft stage, the adaptive join and the drain, in the order of precedence of the
/// Original.
pub(super) fn combine_round(
    result: SpecResult<Option<DraftBatch>>,
    join: Result<()>,
    drain: Result<()>,
    draft_stage_admitted: bool,
) -> SpecResult<Option<DraftBatch>> {
    match (result, join) {
        (_, Err(e)) if draft_stage_admitted => Err(e.into()),
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(e.into()),
        (Ok(next), Ok(())) => match drain {
            Err(e) => Err(e.into()),
            Ok(()) => Ok(next),
        },
    }
}

/// The part of a committed round that the end of the round reads after the verified owner has been drained.
#[derive(Clone, Copy)]
pub(super) struct RoundFacts {
    round_number: u64,
    t: usize,
    accepted: usize,
    from_lookup: bool,
    matched: usize,
    timed: bool,
    eos: bool,
    choice: Option<Choice>,
}

impl RoundFacts {
    pub(super) fn of<V, A>(round: &CommittedRound<V, A>) -> Self {
        Self {
            round_number: round.round_number,
            t: round.t,
            accepted: round.accepted,
            from_lookup: round.from_lookup,
            matched: round.matched,
            timed: round.timed,
            eos: round.eos,
            choice: round.choice,
        }
    }
}

/// The chain of this round: the request's (`mtp_t - 1` drafts down to `min_p`) or the adaptive plan, clamped to the
/// cells
/// that exist. Draft j writes its K/V at the cell p+a+j, and cells end at `max_context`: near the context's end the
/// round drafts only the cells that exist (upstream `max_steps = min(.., max_cells - (p + a))`, mtp.cpp).
/// Draft 0 always fits: the window's rows did, and a < t. Returns the chain, the floor and whether it was clamped.
fn round_chain(plan: Option<DraftPlan>, config: &SpecConfig, min_p: f32, at: (i64, usize)) -> (usize, f32, bool) {
    let (chain, floor) = match plan {
        Some(p) => (p.max_drafts, p.min_p),
        None => (config.mtp_t - 1, min_p),
    };
    let cell = at.0.saturating_add(at.1 as i64);
    let room = usize::try_from(config.max_context.saturating_sub(cell)).unwrap_or(0).max(1);
    (chain.min(room), floor, chain > room)
}

/// The adaptive policy's trace line of a round (only when the spec trace is on).
fn trace_adaptive(
    config: &SpecConfig,
    (round, c): (&RoundFacts, &Choice),
    (ms, drafts_after): (f64, usize),
    pol: &AdaptivePolicy,
) {
    if !config.trace_rounds {
        return;
    }
    let plan = pol.draft_plan();
    eprintln!(
        "DBG spec-trace r={} t={} src={:?} acc={} ms={:.2} E={:.2} rate={:.4} explored={} drafts={} \
         next_plan={}/{:.2} bar={:.3} slope={:.2}",
        round.round_number,
        round.t,
        c.origin,
        round.accepted,
        ms,
        c.expected,
        c.rate,
        c.explored as u8,
        drafts_after,
        plan.max_drafts,
        plan.min_p,
        pol.bar(),
        pol.row_slope_ms()
    );
}

/// The fixed-width policy's trace line of a round (only when the spec trace is on).
fn trace_fixed(config: &SpecConfig, round: &RoundFacts, (ms, drafts_after): (f64, usize)) {
    if !config.trace_rounds {
        return;
    }
    eprintln!(
        "DBG spec-trace r={} t={} src={} acc={} ms={:.2} drafts={}",
        round.round_number,
        round.t,
        if round.from_lookup { "Lookup" } else { "Mtp" },
        round.accepted,
        ms,
        drafts_after
    );
}

/// The draft rows conditioned on the verified window of the round.
fn draft_batch<E: OriginalSpecEngine>(
    engine: &mut E,
    round: &CommittedRound<E::Verified, E::AdaptiveWork>,
    r: &mut Request,
    prepared: (DraftPreparation, f32, bool),
) -> SpecResult<Option<DraftBatch>> {
    let (preparation, floor, coupled) = prepared;
    preparation
        .after_verified(
            engine,
            &round.verified,
            VerifiedWindow {
                first_cell: round.position,
                accepted: round.accepted,
                outputs: &round.outputs[..round.t],
                consumed: &r.consumed,
                vetted: &mut r.vetted,
            },
            DraftSampling { min_p: floor, coupled },
        )
        .map(Some)
        .map_err(Into::into)
}

impl OriginalSpecController {
    /// The receipt belongs to this controller's pending round.
    pub(super) fn round_admission<V, A>(&self, round: &CommittedRound<V, A>) -> Result<()> {
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.owner, &round.owner)
            || !r.pending_draft
            || self.rounds != round.round_number
            || r.position != round.next_position
            || r.input != round.outputs[round.accepted]
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// The draft stage of an admitted round: `None` when the request ended (EOS/length skip drafting).
    pub(super) fn draft_after_round<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        round: &CommittedRound<E::Verified, E::AdaptiveWork>,
    ) -> SpecResult<Option<DraftBatch>> {
        let r = self.request.as_mut().ok_or(Error::IdentityMismatch)?;
        if let Some(e) = round.bookkeeping_error {
            return Err(e.into());
        }
        // The request ended, or the MTP chain is zero: nothing is drafted and the next window is the committed token.
        if (r.finished && !self.final_draft) || self.config.mtp_t <= 1 {
            return Ok(None);
        }
        let (chain, floor, clamped) = round_chain(self.plan, &self.config, r.min_p, (round.position, round.accepted));
        // A fixed chain never needed a plan; a clamped one does (and restores the full chain on the next round).
        let planned = if self.plan.is_some() || clamped || self.chain_clamped {
            engine.set_draft_plan(chain, floor)
        } else {
            Ok(())
        };
        self.chain_clamped = clamped;
        let preparation =
            DraftPreparation::new(self.config.max_t, chain, self.config.vocabulary, self.config.serving_cells);
        match (planned, preparation) {
            (Err(e), _) | (_, Err(e)) => Err(e.into()),
            (Ok(()), Ok(preparation)) => draft_batch(engine, round, r, (preparation, floor, self.config.coupled)),
        }
    }

    /// Commit remains real, but this failed request cannot continue with stale draft logits or an unknown completed
    /// source.
    pub(super) fn fail_request(&mut self) {
        self.failed = true;
        if let Some(r) = self.request.as_mut() {
            r.pending_draft = false;
            r.finished = true;
        }
    }

    /// The round succeeded: adopt the next draft, feed the window policy with the round's measured cost, check the
    /// cancel.
    pub(super) fn adopt_draft(
        &mut self,
        round: &RoundFacts,
        next: Option<DraftBatch>,
        round_ms: impl FnOnce() -> f64,
        mut cancel: impl FnMut() -> bool,
    ) -> SpecResult<()> {
        let _adopt = crate::qwen_forward::original_serve_profile::span("round.adopt");
        let r = self.request.as_mut().ok_or(Error::IdentityMismatch)?;
        let drafts_after = next.as_ref().map_or(0, |b| b.produced());
        r.drafts = next.unwrap_or_else(DraftBatch::empty);
        r.pending_draft = false;
        let ms = round_ms();
        if round.timed && !round.eos {
            self.observe_round(round, ms, drafts_after)?;
        }
        if cancel() {
            if let Some(r) = self.request.as_mut() {
                r.finished = true;
            }
            return Err(SpecError::Cancelled);
        }
        Ok(())
    }

    /// The fixed-width draft policy learns from the round; a refusal ends the request.
    fn observe_fixed(&mut self, round: &RoundFacts, ms: f64) -> SpecResult<()> {
        let outcome = RoundOutcome {
            from_lookup: round.from_lookup,
            t: round.t,
            accepted: round.accepted,
            matched: round.matched,
        };
        if let Err(e) = self.policy.observe(outcome, ms) {
            if let Some(r) = self.request.as_mut() {
                r.finished = true;
            }
            return Err(crate::qwen_forward::contract::Error::from(e).into());
        }
        Ok(())
    }

    /// The timed round's observation: the adaptive policy (and its next plan), or the fixed-width draft policy.
    fn observe_round(&mut self, round: &RoundFacts, ms: f64, drafts_after: usize) -> SpecResult<()> {
        match (self.adaptive.as_mut(), round.choice.as_ref()) {
            (Some(pol), Some(c)) => {
                pol.observe(c, round.accepted, ms, drafts_after);
                self.plan = Some(pol.draft_plan());
                trace_adaptive(&self.config, (round, c), (ms, drafts_after), pol);
            }
            _ => {
                if self.adaptive.is_none() {
                    self.observe_fixed(round, ms)?;
                }
                trace_fixed(&self.config, round, (ms, drafts_after));
            }
        }
        let flags =
            RoundFlags { from_lookup: round.from_lookup, was_explored: round.choice.is_some_and(|c| c.explored) };
        self.stats.record(round.t, round.accepted, flags, ms);
        Ok(())
    }
}
