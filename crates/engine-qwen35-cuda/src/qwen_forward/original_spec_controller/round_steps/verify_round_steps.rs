//! The verify half of `OriginalSpecController::verify_commit`: plan the window (adaptive or suffix), admit its outputs
//! and run it, with the same checks, restores and log lines. The commit half is `commit_round_steps`.

use super::{
    AdaptivePolicy, Choice, DraftPolicy, Error, MAX_T, NanGuard, Offer, Origin, OriginalSpecController,
    OriginalSpecEngine, Request, SpecConfig, SpecError, SpecResult, SuffixDrafter, WindowFailure,
};

/// The window the round will verify: its width and where the extra rows come from.
pub(super) struct WindowPlan {
    pub(super) t: usize,
    suffix_tokens: [i32; MAX_T],
    pub(super) lookup: bool,
    pub(super) matched: usize,
    pub(super) choice: Option<Choice>,
}

/// What the round bookkeeping decided once the prefix was committed.
pub(super) struct RoundBooks {
    pub(super) timed: bool,
    pub(super) emitted: usize,
    pub(super) eos: bool,
    pub(super) bookkeeping_error: Option<Error>,
}

/// The fixed facts of one round, shared by the verify loop and its failure handling.
pub(super) struct Round<'x, E: OriginalSpecEngine> {
    pub(super) p: i64,
    pub(super) t: usize,
    pub(super) inputs: &'x [i32; MAX_T],
    pub(super) target: &'x E::TargetCheckpoint,
    pub(super) draft: &'x E::DraftCheckpoint,
}

/// Adaptive window: every offered row (MTP chain up to its plan, suffix continuation of any agreement) is a
/// candidate; the policy verifies the prefix with the best expected tokens per ms.
fn plan_adaptive(
    pol: &mut AdaptivePolicy,
    suffix: &mut SuffixDrafter,
    config: &SpecConfig,
    r: &Request,
    plan: &mut WindowPlan,
) {
    plan.t = 1;
    if r.first_window {
        return;
    }
    let (mut k, mut agrees) = (0, false);
    if config.suffix_min_match > 0 {
        k = suffix.propose(&mut plan.suffix_tokens[..config.max_t - 1]);
        plan.matched = suffix.last_match();
        agrees = k > 0 && r.drafts.produced() > 0 && plan.suffix_tokens[0] == r.drafts.ids()[0];
    }
    let n = r.drafts.produced().min(config.max_t - 1);
    let c = pol.choose(&Offer {
        mtp_probs: &r.drafts.probabilities()[..n],
        suffix_k: k,
        suffix_match: plan.matched,
        suffix_agrees: agrees,
    });
    plan.t = c.t;
    plan.lookup = c.origin == Origin::Suffix && plan.t > 1;
    plan.choice = Some(c);
}

/// The fixed-width window with a suffix continuation when the draft policy takes it.
fn plan_suffix(
    policy: &DraftPolicy,
    suffix: &mut SuffixDrafter,
    config: &SpecConfig,
    r: &Request,
    plan: &mut WindowPlan,
) {
    let k = suffix.propose(&mut plan.suffix_tokens[..config.max_t - 1]);
    plan.matched = suffix.last_match();
    if k > 0 && plan.suffix_tokens[0] == r.drafts.ids()[0] {
        let pick = policy.choose(plan.t, k, plan.matched);
        if pick.lookup {
            plan.t = pick.t;
            plan.lookup = true;
        }
    }
}

/// The rows the window verifies: the pending input, then the draft (or suffix) rows.
pub(super) fn window_inputs(r: &Request, plan: &WindowPlan) -> [i32; MAX_T] {
    let mut inputs = [0; MAX_T];
    inputs[0] = r.input;
    for (i, input) in inputs.iter_mut().enumerate().take(plan.t).skip(1) {
        *input = if plan.lookup { plan.suffix_tokens[i - 1] } else { r.drafts.ids()[i - 1] };
    }
    inputs
}

/// The window's outputs are one per row and every one a token of the vocabulary.
fn admit_outputs<E: OriginalSpecEngine>(
    engine: &E,
    round: &Round<'_, E>,
    v: &E::Verified,
    vocabulary: u32,
) -> std::result::Result<(), Error> {
    engine.validate_verified(v, round.p, &round.inputs[..round.t])?;
    let out = engine.outputs(v);
    if out.len() != round.t {
        return Err(Error::IdentityMismatch);
    }
    if out.iter().any(|&x| x < 0 || x as u32 >= vocabulary) {
        return Err(Error::InvalidToken);
    }
    Ok(())
}

/// One verify attempt: stage and run the window, admit its outputs, apply the debug injection. A failure hands back the
/// window (when there is one) so the caller can drain it.
fn run_window<E: OriginalSpecEngine>(
    engine: &mut E,
    round: &Round<'_, E>,
    consumed: &[i32],
    checks: (u32, NanGuard, u64, u32),
) -> std::result::Result<E::Verified, (Error, Option<E::Verified>)> {
    let (vocabulary, guard, windows_checked, attempt) = checks;
    let (p, t, inputs) = (round.p, round.t, round.inputs);
    let prepared = (|| {
        engine.apply_pending()?;
        engine.verify(p, &inputs[..t], consumed)
    })();
    let v = match prepared {
        Err(e) => return Err((e, None)),
        Ok(v) => v,
    };
    match admit_outputs(engine, round, &v, vocabulary) {
        Err(e) => Err((e, Some(v))),
        // the debug injection of upstream's LELEKA_NAN_INJECT: the n-th checked window (first `times` attempts) reads
        // as non-finite
        Ok(()) => {
            if guard.injects(windows_checked, attempt) {
                Err((Error::NonFinite, Some(v)))
            } else {
                Ok(v)
            }
        }
    }
}

impl OriginalSpecController {
    /// The width of this round's window and the rows that fill it.
    pub(super) fn plan_window(&mut self) -> SpecResult<WindowPlan> {
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let mut plan =
            WindowPlan { t: self.config.mtp_t, suffix_tokens: [0; MAX_T], lookup: false, matched: 0, choice: None };
        if r.min_p > 0.0 {
            plan.t = 1;
            while plan.t < self.config.mtp_t && r.drafts.probabilities()[plan.t - 1] >= r.min_p {
                plan.t += 1;
            }
        }
        if r.first_window {
            plan.t = 1;
        }
        if let Some(pol) = self.adaptive.as_mut() {
            plan_adaptive(pol, &mut self.suffix, &self.config, r, &mut plan);
        } else if self.config.suffix_min_match > 0 && !r.first_window {
            plan_suffix(&self.policy, &mut self.suffix, &self.config, r, &mut plan);
        }
        Ok(plan)
    }

    fn shrink_window(plan: &mut WindowPlan, room: i64) {
        if (plan.t as i64) > room {
            // A shrunk window is not the policy's offer: its observation would teach the wrong width.
            plan.t = room as usize;
            plan.choice = None;
            if plan.t == 1 {
                plan.lookup = false;
            }
        }
    }

    /// Rows p .. p+t-1 each need a cell: past `max_context` there is none. Upstream 41cf05a0 (`e85567b6`, generate.cpp
    /// `room`): near the context's end the window takes only the rows that fit (the admission checked the prompt,
    /// `max_new`
    /// and 8 cells of margin, which a full window of up to 8 rows can overrun). No room at all ends the request as
    /// length
    /// (`false`).
    pub(super) fn fit_window(&mut self, plan: &mut WindowPlan) -> SpecResult<bool> {
        let r = self.request.as_ref().ok_or(Error::IdentityMismatch)?;
        let p = r.position;
        let room = self.config.max_context.checked_sub(p).ok_or(Error::Overflow)?;
        if room < 1 {
            self.request.as_mut().ok_or(Error::IdentityMismatch)?.finished = true;
            return Ok(false);
        }
        Self::shrink_window(plan, room);
        if r.consumed.len().checked_add(plan.t).ok_or(Error::Overflow)? > r.consumed.capacity() {
            return Err(Error::InputAllocation.into());
        }
        if self.config.suffix_min_match > 0 {
            self.suffix.reserve_append(plan.t)?;
        }
        Ok(true)
    }

    /// NaN guard (upstream LELEKA_NAN_GUARD, f332a855 / 894f133b): a window whose logits or stage outputs are not
    /// finite is run again from
    /// this round's checkpoints instead of failing the request. Nothing of the window is committed or emitted before
    /// it passed, and the
    /// restore is the one `abort` does. Off: the first failure aborts, exactly as before.
    pub(super) fn verify_window<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        round: &Round<'_, E>,
        cancel: &mut impl FnMut() -> bool,
    ) -> SpecResult<E::Verified> {
        self.windows_checked = self.windows_checked.saturating_add(1);
        let mut attempt = 0u32;
        loop {
            let consumed = &self.request.as_ref().ok_or(Error::IdentityMismatch)?.consumed;
            let checks = (self.config.vocabulary, self.config.nan_guard, self.windows_checked, attempt);
            match run_window(engine, round, consumed, checks) {
                Ok(v) => {
                    if attempt > 0 {
                        self.note_healed(round.p, round.t, attempt);
                    }
                    return Ok(v);
                }
                Err((e, leftover)) => {
                    if let Some(v) = leftover {
                        let _ = engine.drain_verified(v);
                    }
                    let failure = WindowFailure { error: e, attempt: &mut attempt };
                    if let Some(refused) = self.window_failed(engine, round, failure, cancel) {
                        return Err(refused);
                    }
                }
            }
        }
    }

    fn note_healed(&mut self, p: i64, t: usize, attempt: u32) {
        self.stats.healed += 1;
        leleka_memory::telemetry::nan_guard_healed(&format!("position {p}, {t} rows, after {attempt} restart(s)"));
        eprintln!("leleka-serve nan-guard: healed the window at position {p} ({t} rows) after {attempt} restart(s)");
    }

    /// A window failed: `None` restarts it from the round's checkpoints (the attempt counter advanced), `Some` ends
    /// the round.
    fn window_failed<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        round: &Round<'_, E>,
        failure: WindowFailure<'_>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Option<SpecError> {
        let WindowFailure { error: e, attempt } = failure;
        let (p, t) = (round.p, round.t);
        let guard = self.config.nan_guard;
        let what = format!("position {p}, {t} rows, attempt {} of {}: {e:?}", *attempt + 1, guard.retries);
        if guard.retries > *attempt && matches!(e, Error::NonFinite) && !cancel() {
            return self.retry_window(engine, round, (e, &what), attempt);
        }
        if guard.retries > 0 && matches!(e, Error::NonFinite) {
            leleka_memory::telemetry::nan_guard_unhealed(&what);
            eprintln!("leleka-serve nan-guard: a non-finite window ({what}) was not healed; the request fails");
        }
        Some(self.abort(engine, round.target, round.draft, e.into()))
    }

    /// The window ran on the device and nothing was committed: restoring the checkpoints puts the lineage back,
    /// taking the window back lets the verifier stage the same rows again (a completed, uncommitted window refuses
    /// the next one). `None`: restarted; `Some`: the state is unknown and the round ends.
    fn retry_window<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        round: &Round<'_, E>,
        failed: (Error, &str),
        attempt: &mut u32,
    ) -> Option<SpecError> {
        let (e, what) = failed;
        let restored = (engine.restore_target(round.target), engine.restore_draft(round.draft));
        let taken_back = if restored.0.is_ok() && restored.1.is_ok() { engine.discard_window() } else { Ok(()) };
        if restored.0.is_ok() && restored.1.is_ok() && taken_back.is_ok() {
            *attempt += 1;
            eprintln!("leleka-serve nan-guard: a non-finite window ({what}); the round restarts from its checkpoint");
            return None;
        }
        let outcomes = format!("{:?}, restore draft {:?}, take back {:?}", restored.0, restored.1, taken_back);
        self.fail_undone(what, outcomes);
        Some(e.into())
    }

    /// The checkpoint could not be restored or the window not taken back: the state is unknown, nothing to retry on.
    fn fail_undone(&mut self, what: &str, outcomes: String) {
        self.failed = true;
        if let Some(rq) = self.request.as_mut() {
            rq.finished = true;
        }
        leleka_memory::telemetry::nan_guard_unhealed(&format!("{what}; the round could not be undone"));
        eprintln!(
            "leleka-serve nan-guard: a non-finite window ({what}) and the round could not be undone \
             (restore target {outcomes})"
        );
    }

    /// The prefix is committed: the request's tokens, position and completion, and the suffix drafter's history.
    pub(super) fn book_round(
        &mut self,
        rows: (&[i32; MAX_T], &[i32; MAX_T]),
        accepted: usize,
        next: i64,
        next_round: u64,
    ) -> SpecResult<RoundBooks> {
        let (inputs, outputs) = rows;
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
        Ok(RoundBooks { timed, emitted, eos, bookkeeping_error })
    }
}
