//! Moved out of the parent module by STRA-338: impl OriginalSpecController.

#[allow(unused_imports)]
use super::*;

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
        mut cancel: impl FnMut() -> bool,
    ) -> SpecResult<()> {
        let admission = (|| {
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
        })();
        // Original serve checks the completed adaptive refill before drafted.
        // Earlier authority/bookkeeping refusals still preserve their primary.
        let draft_stage_admitted = admission.is_ok() && round.bookkeeping_error.is_none();
        let result: SpecResult<Option<DraftBatch>> = match admission {
            Err(e) => Err(e.into()),
            Ok(()) => {
                let r = self.request.as_mut().ok_or(Error::IdentityMismatch)?;
                if let Some(e) = round.bookkeeping_error {
                    Err(e.into())
                } else if r.finished && !self.final_draft {
                    Ok(None)
                } else {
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
            }
        };
        let join = match round.work.take() {
            Some(work) => engine.join_adaptation(work),
            None => Err(Error::IdentityMismatch),
        };
        let drain = engine.drain_verified(round.verified);
        let result = match (result, join) {
            (_, Err(e)) if draft_stage_admitted => Err(e.into()),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e.into()),
            (Ok(next), Ok(())) => match drain {
                Err(e) => Err(e.into()),
                Ok(()) => Ok(next),
            },
        };
        match result {
            Err(e) => {
                // Commit remains real, but this failed request cannot continue
                // with stale draft logits or an unknown completed source.
                self.failed = true;
                if let Some(r) = self.request.as_mut() {
                    r.pending_draft = false;
                    r.finished = true;
                }
                Err(e)
            }
            Ok(next) => {
                let r = self.request.as_mut().ok_or(Error::IdentityMismatch)?;
                let drafts_after = next.as_ref().map_or(0, |b| b.produced());
                if let Some(batch) = next {
                    r.drafts = batch;
                }
                r.pending_draft = false;
                let ms = round_ms();
                if round.timed && !round.eos {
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
                                if let Err(e) =
                                    self.policy.observe(round.from_lookup, round.t, round.accepted, round.matched, ms)
                                {
                                    r.finished = true;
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
                    self.stats.record(
                        round.t,
                        round.accepted,
                        round.from_lookup,
                        round.choice.is_some_and(|c| c.explored),
                        ms,
                    );
                }
                if cancel() {
                    r.finished = true;
                    return Err(SpecError::Cancelled);
                }
                Ok(())
            }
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
