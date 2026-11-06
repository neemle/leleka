//! Phases of `OriginalSpecController::finish_round`, moved out of it by STRA-338 (size): each helper does one step of the
//! round's end in the order `finish_round` did it.

#[allow(unused_imports)]
use super::*;

/// The round's final result from the draft stage, the adaptive join and the drain, in the order of precedence of the Original.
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
        if r.finished && !self.final_draft {
            return Ok(None);
        }
        // the chain of this round: the request's (`mtp_t - 1` drafts down to `min_p`) or the adaptive plan
        let (chain, floor) = match self.plan {
            Some(p) => (p.max_drafts, p.min_p),
            None => (self.config.mtp_t - 1, r.min_p),
        };
        // Draft j writes its K/V at the cell p+a+j, and cells end at `max_context`: near the context's end the
        // round drafts only the cells that exist (upstream `max_steps = min(.., max_cells - (p + a))`, mtp.cpp).
        // Draft 0 always fits: the window's rows did, and a < t.
        let cell = round.position.saturating_add(round.accepted as i64);
        let room = usize::try_from(self.config.max_context.saturating_sub(cell)).unwrap_or(0).max(1);
        let clamped = chain > room;
        let chain = chain.min(room);
        // A fixed chain never needed a plan; a clamped one does (and restores the full chain on the next round).
        let planned = if self.plan.is_some() || clamped || self.chain_clamped {
            engine.set_draft_plan(chain, floor)
        } else {
            Ok(())
        };
        self.chain_clamped = clamped;
        let preparation = DraftPreparation::new(self.config.max_t, chain, self.config.vocabulary);
        match (planned, preparation) {
            (Err(e), _) | (_, Err(e)) => Err(e.into()),
            (Ok(()), Ok(preparation)) => preparation
                .after_verified(
                    engine,
                    &round.verified,
                    round.position,
                    round.accepted,
                    &round.outputs[..round.t],
                    &r.consumed,
                    &mut r.vetted,
                    floor,
                    self.config.coupled,
                )
                .map(Some)
                .map_err(Into::into),
        }
    }

    /// Commit remains real, but this failed request cannot continue with stale draft logits or an unknown completed source.
    pub(super) fn fail_request(&mut self) {
        self.failed = true;
        if let Some(r) = self.request.as_mut() {
            r.pending_draft = false;
            r.finished = true;
        }
    }

    /// The round succeeded: adopt the next draft, feed the window policy with the round's measured cost, check the cancel.
    pub(super) fn adopt_draft(
        &mut self,
        round: &RoundFacts,
        next: Option<DraftBatch>,
        round_ms: impl FnOnce() -> f64,
        mut cancel: impl FnMut() -> bool,
    ) -> SpecResult<()> {
        let r = self.request.as_mut().ok_or(Error::IdentityMismatch)?;
        let drafts_after = next.as_ref().map_or(0, |b| b.produced());
        if let Some(batch) = next {
            r.drafts = batch;
        }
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

    /// The timed round's observation: the adaptive policy (and its next plan), or the fixed-width draft policy.
    fn observe_round(&mut self, round: &RoundFacts, ms: f64, drafts_after: usize) -> SpecResult<()> {
        match (self.adaptive.as_mut(), round.choice.as_ref()) {
            (Some(pol), Some(c)) => {
                pol.observe(c, round.accepted, ms, drafts_after);
                self.plan = Some(pol.draft_plan());
                if trace_enabled() {
                    let plan = self.plan.unwrap_or(DraftPlan { max_drafts: 0, min_p: 0.0 });
                    eprintln!(
                        "DBG spec-trace r={} t={} src={:?} acc={} ms={:.2} E={:.2} rate={:.4} explored={} drafts={} next_plan={}/{:.2} bar={:.3} slope={:.2}",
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
            }
            _ => {
                if self.adaptive.is_none() {
                    if let Err(e) = self.policy.observe(round.from_lookup, round.t, round.accepted, round.matched, ms) {
                        if let Some(r) = self.request.as_mut() {
                            r.finished = true;
                        }
                        return Err(crate::qwen_forward::contract::Error::from(e).into());
                    }
                }
                if trace_enabled() {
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
            }
        }
        self.stats.record(round.t, round.accepted, round.from_lookup, round.choice.is_some_and(|c| c.explored), ms);
        Ok(())
    }
}
