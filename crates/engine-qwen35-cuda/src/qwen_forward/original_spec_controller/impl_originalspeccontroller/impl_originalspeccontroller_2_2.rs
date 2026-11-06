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
        let mut t = self.config.mtp_t;
        if r.min_p > 0.0 {
            t = 1;
            while t < self.config.mtp_t && r.drafts.probabilities()[t - 1] >= r.min_p {
                t += 1;
            }
        }
        if r.first_window {
            t = 1;
        }
        let mut suffix_tokens = [0; MAX_T];
        let (mut lookup, mut matched) = (false, 0);
        let mut choice = None;
        if let Some(pol) = self.adaptive.as_mut() {
            // Adaptive window: every offered row (MTP chain up to its plan, suffix continuation of any agreement) is a
            // candidate; the policy verifies the prefix with the best expected tokens per ms.
            t = 1;
            if !r.first_window {
                let (mut k, mut agrees) = (0, false);
                if self.config.suffix_min_match > 0 {
                    k = self.suffix.propose(&mut suffix_tokens[..self.config.max_t - 1]);
                    matched = self.suffix.last_match();
                    agrees = k > 0 && r.drafts.produced() > 0 && suffix_tokens[0] == r.drafts.ids()[0];
                }
                let n = r.drafts.produced().min(self.config.max_t - 1);
                let c = pol.choose(&Offer {
                    mtp_probs: &r.drafts.probabilities()[..n],
                    suffix_k: k,
                    suffix_match: matched,
                    suffix_agrees: agrees,
                });
                t = c.t;
                lookup = c.origin == Origin::Suffix && t > 1;
                choice = Some(c);
            }
        } else if self.config.suffix_min_match > 0 && !r.first_window {
            let k = self.suffix.propose(&mut suffix_tokens[..self.config.max_t - 1]);
            matched = self.suffix.last_match();
            if k > 0 && suffix_tokens[0] == r.drafts.ids()[0] {
                let pick = self.policy.choose(t, k, matched);
                if pick.lookup {
                    t = pick.t;
                    lookup = true;
                }
            }
        }
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let p = r.position;
        // Rows p .. p+t-1 each need a cell: past `max_context` there is none. Upstream 41cf05a0 (`e85567b6`, generate.cpp
        // `room`): near the context's end the window takes only the rows that fit (the admission checked the prompt, `max_new`
        // and 8 cells of margin, which a full window of up to 8 rows can overrun). No room at all ends the request as length.
        let room = self.config.max_context.checked_sub(p).ok_or(Error::Overflow)?;
        if room < 1 {
            self.request.as_mut().ok_or(Error::IdentityMismatch)?.finished = true;
            return Ok(None);
        }
        if (t as i64) > room {
            // A shrunk window is not the policy's offer: its observation would teach the wrong width.
            t = room as usize;
            choice = None;
            if t == 1 {
                lookup = false;
            }
        }
        if r.consumed.len().checked_add(t).ok_or(Error::Overflow)? > r.consumed.capacity() {
            return Err(Error::InputAllocation.into());
        }
        if self.config.suffix_min_match > 0 {
            self.suffix.reserve_append(t)?;
        }
        let mut inputs = [0; MAX_T];
        inputs[0] = r.input;
        for i in 1..t {
            inputs[i] = if lookup { suffix_tokens[i - 1] } else { r.drafts.ids()[i - 1] };
        }
        let next_round = self.rounds.checked_add(1).ok_or(Error::Overflow)?;
        let target = engine.checkpoint_target()?;
        let draft = engine.checkpoint_draft()?;
        // NaN guard (upstream STRATA_NAN_GUARD, f332a855 / 894f133b): a window whose logits or stage outputs are not finite is run again from
        // this round's checkpoints instead of failing the request. Nothing of the window is committed or emitted before it passed, and the
        // restore is the one `abort` does. Off: the first failure aborts, exactly as before.
        let guard = self.config.nan_guard;
        self.windows_checked = self.windows_checked.saturating_add(1);
        let mut attempt = 0u32;
        let mut verified = loop {
            let prepared = (|| {
                engine.apply_pending()?;
                engine.verify(p, &inputs[..t], &r.consumed)
            })();
            let judged = match prepared {
                Err(e) => Err((e, None)),
                Ok(v) => {
                    let admission = (|| {
                        engine.validate_verified(&v, p, &inputs[..t])?;
                        let out = engine.outputs(&v);
                        if out.len() != t {
                            return Err(Error::IdentityMismatch);
                        }
                        if out.iter().any(|&x| x < 0 || x as u32 >= self.config.vocabulary) {
                            return Err(Error::InvalidToken);
                        }
                        Ok(())
                    })();
                    match admission {
                        Err(e) => Err((e, Some(v))),
                        // the debug injection of upstream's STRATA_NAN_INJECT: the n-th checked window (first `times` attempts) reads as non-finite
                        Ok(()) => {
                            if guard.injects(self.windows_checked, attempt) {
                                Err((Error::NonFinite, Some(v)))
                            } else {
                                Ok(v)
                            }
                        }
                    }
                }
            };
            match judged {
                Ok(v) => break v,
                Err((e, leftover)) => {
                    if let Some(v) = leftover {
                        let _ = engine.drain_verified(v);
                    }
                    let what = format!("position {p}, {t} rows, attempt {} of {}: {e:?}", attempt + 1, guard.retries);
                    if guard.retries > attempt && matches!(e, Error::NonFinite) && !cancel() {
                        // The window ran on the device and nothing was committed: restoring the checkpoints puts the lineage back, taking the
                        // window back lets the verifier stage the same rows again (a completed, uncommitted window refuses the next one).
                        let restored = (engine.restore_target(&target), engine.restore_draft(&draft));
                        let taken_back =
                            if restored.0.is_ok() && restored.1.is_ok() { engine.discard_window() } else { Ok(()) };
                        if restored.0.is_ok() && restored.1.is_ok() && taken_back.is_ok() {
                            attempt += 1;
                            eprintln!(
                                "leleka-serve nan-guard: a non-finite window ({what}); the round restarts from its checkpoint"
                            );
                            continue;
                        }
                        // the checkpoint could not be restored or the window not taken back: the state is unknown, nothing to retry on
                        self.failed = true;
                        if let Some(rq) = self.request.as_mut() {
                            rq.finished = true;
                        }
                        leleka_memory::telemetry::nan_guard_unhealed(&format!("{what}; the round could not be undone"));
                        eprintln!(
                            "leleka-serve nan-guard: a non-finite window ({what}) and the round could not be undone (restore target {:?}, restore draft {:?}, take back {:?})",
                            restored.0, restored.1, taken_back
                        );
                        return Err(e.into());
                    }
                    if guard.retries > 0 && matches!(e, Error::NonFinite) {
                        leleka_memory::telemetry::nan_guard_unhealed(&what);
                        eprintln!(
                            "leleka-serve nan-guard: a non-finite window ({what}) was not healed; the request fails"
                        );
                    }
                    return Err(self.abort(engine, &target, &draft, e.into()));
                }
            }
        };
        if attempt > 0 {
            self.stats.healed += 1;
            leleka_memory::telemetry::nan_guard_healed(&format!("position {p}, {t} rows, after {attempt} restart(s)"));
            eprintln!(
                "leleka-serve nan-guard: healed the window at position {p} ({t} rows) after {attempt} restart(s)"
            );
        }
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
        if lookup {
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
        let r = self.request.as_mut().ok_or(Error::IdentityMismatch)?;
        let timed = !r.first_window;
        r.consumed.extend_from_slice(&inputs[..accepted + 1]);
        r.first_window = false;
        let mut emitted = 0;
        let mut eos = false;
        while emitted <= accepted && r.produced < r.max_new && !eos {
            eos = r.eos.contains(&outputs[emitted]);
            emitted += 1;
            r.produced += 1;
        }
        let bookkeeping_error =
            if self.config.suffix_min_match > 0 { self.suffix.append(&outputs[..emitted]).err() } else { None };
        r.input = outputs[accepted];
        r.position = next;
        r.pending_draft = true;
        r.finished = eos || r.produced >= r.max_new;
        self.rounds = next_round;
        // Store the actual pending adaptive owner with the committed receipt.
        Ok(Some(CommittedRound {
            verified,
            outputs,
            emitted,
            t,
            accepted,
            position: p,
            from_lookup: lookup,
            matched,
            timed,
            eos,
            choice,
            next_position: next,
            round_number: next_round,
            work: Some(work),
            owner: Rc::clone(&self.owner),
            bookkeeping_error,
        }))
    }
}
