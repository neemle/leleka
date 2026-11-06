//! Moved out of the parent module by STRA-338: impl OriginalFirstDraftEngine_for_OriginalServeEngine, impl OriginalServeSettings, fn serve_request, fn tr_port, impl OriginalServePort_for_TracePort.

#[allow(unused_imports)]
use super::*;

/// Seed receipt for the CLI `draft_first` path; same one-shot caching.
impl<P: OriginalServePort> OriginalFirstDraftEngine<P::Seed> for OriginalServeEngine<P> {
    fn replay_first_seed_kv(&mut self, _seed: &P::Seed, t: usize, cell: i64, token: i32) -> Result<()> {
        self.usable()?;
        if t != self.max_t
            || cell < 0
            || token < 0
            || token as u32 >= self.vocabulary
            || self.commit_pending
            || !matches!(self.first, FirstStage::Idle)
            || !matches!(self.draft, DraftStage::Idle)
            || self.live_windows != 0
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn full_first_seed(&mut self, seed: &P::Seed, cell: i64, token: i32, coupled: bool) -> Result<DraftPick> {
        self.usable()?;
        if !matches!(self.first, FirstStage::Idle) {
            return Err(Error::IdentityMismatch);
        }
        let completion = self.port.draft_first(seed, self.max_t, cell, token, self.max_drafts, self.min_p, coupled)?;
        completion.validate(self.vocabulary, self.max_drafts.max(1), cell, 0)?;
        let pick = self.cached_pick(&completion, 0);
        self.first = FirstStage::Seeded { completion, next: 1, cell };
        Ok(pick)
    }
    fn first_chain_step(&mut self, cell: i64, j: usize, previous_token: i32, _coupled: bool) -> Result<DraftPick> {
        self.usable()?;
        let FirstStage::Seeded { completion, next, cell: first } = &self.first else {
            return Err(Error::IdentityMismatch);
        };
        if j != *next
            || j >= completion.ids.len()
            || cell != first.checked_add(j as i64).ok_or(Error::Overflow)?
            || previous_token != completion.ids[j - 1]
        {
            return Err(Error::IdentityMismatch);
        }
        let pick = self.cached_pick(completion, j);
        if let FirstStage::Seeded { next, .. } = &mut self.first {
            *next += 1;
        }
        Ok(pick)
    }
    fn drain_first_seed(&mut self) -> Result<()> {
        let drained = self.port.drain_first();
        self.first = FirstStage::Idle;
        if drained.is_err() {
            self.poisoned = true;
        }
        drained
    }
}
impl OriginalServeSettings {
    pub(crate) fn mode17(max_context: i64, vocabulary: u32, coupled: bool) -> Self {
        const SPEC: usize = 4;
        const SUFFIX: usize = 3;
        Self {
            max_t: (SPEC + 2).min(MAX_T),
            mtp_max_t: SPEC,
            max_context,
            vocabulary,
            suffix_min_match: SUFFIX,
            coupled,
            adaptive: None,
            nan_guard: NanGuard::off(),
            request_min_p: None,
        }
    }
    /// Mode17 with the operator's overrides from the environment (read once per stack):
    /// `LELEKA_SPEC` (the Original's `--spec`: MTP window, verify windows up to `spec + 2`, at most 8),
    /// `LELEKA_SPEC_MTP_MAX_T` (`--mtp-max-t`, 0 = spec), `LELEKA_SPEC_SUFFIX` (`--suffix-draft`, 0 = off), and
    /// `LELEKA_SPEC_ADAPTIVE=on` (adaptive window; widest window `LELEKA_SPEC_ADAPTIVE_MAX_T`, default 8 rows, MTP chain up
    /// to `max_t - 1` drafts). Unset = mode17 exactly.
    pub(crate) fn from_environment(max_context: i64, vocabulary: u32, coupled: bool, env: &impl EnvSource) -> Self {
        let num = |name: &str| env.get(name).and_then(|v| v.trim().parse::<usize>().ok());
        let mut s = Self::mode17(max_context, vocabulary, coupled);
        s.nan_guard = NanGuard::from_environment(env);
        if let Some(spec) = num("LELEKA_SPEC") {
            let spec = spec.clamp(2, MAX_T);
            s.max_t = (spec + 2).min(MAX_T);
            s.mtp_max_t = spec;
        }
        if let Some(m) = num("LELEKA_SPEC_MTP_MAX_T") {
            s.mtp_max_t = if m == 0 { s.max_t.min(s.mtp_max_t) } else { m.min(s.max_t) };
        }
        if let Some(n) = num("LELEKA_SPEC_SUFFIX") {
            s.suffix_min_match = n;
        }
        let explicit = env.get("LELEKA_SPEC_ADAPTIVE");
        if Self::adaptive_wanted(explicit.as_deref(), env.is_set("LELEKA_SPEC")) {
            let max_t = num("LELEKA_SPEC_ADAPTIVE_MAX_T").unwrap_or(MAX_T).clamp(2, MAX_T);
            s.max_t = max_t;
            s.mtp_max_t = max_t;
            s.adaptive = Some(super::super::original_spec_adaptive_env::from_environment(
                AdaptiveConfig::new(max_t, max_t - 1),
                env,
            ));
        }
        s
    }
    /// Adaptive window or the fixed mode17 window: an explicit `LELEKA_SPEC_ADAPTIVE` (`on`/`1`/`yes` or `off`/`0`/`no`) decides; otherwise
    /// a fixed `LELEKA_SPEC=N` means the fixed window and nothing set means [`ADAPTIVE_DEFAULT`].
    pub(crate) fn adaptive_wanted(explicit: Option<&str>, fixed_spec_set: bool) -> bool {
        match explicit {
            Some("on" | "1" | "yes") => true,
            Some("off" | "0" | "no") => false,
            _ => !fixed_spec_set && ADAPTIVE_DEFAULT,
        }
    }
    /// `LELEKA_SPEC_ARMS=fixed3,fixed4,fixed6,adaptive`: named window policies one process can switch between per request (an
    /// A/B inside one model load, same tier and caches). `fixedN` is the Original's `--spec N` (suffix 3), `adaptive` the
    /// adaptive window; the verifier is built for the widest arm. Empty when unset.
    pub(crate) fn arms_from_environment(
        max_context: i64,
        vocabulary: u32,
        coupled: bool,
        env: &impl EnvSource,
    ) -> Vec<(String, Self)> {
        let Some(list) = env.get("LELEKA_SPEC_ARMS") else { return Vec::new() };
        let base = Self::from_environment(max_context, vocabulary, coupled, env);
        let mut arms = Vec::new();
        for entry in list.split(',').map(str::trim).filter(|l| !l.is_empty()) {
            if let Some(arm) = base.arm(entry, env) {
                arms.push((entry.to_owned(), arm));
            }
        }
        arms
    }
    /// One `LELEKA_SPEC_ARMS` entry; `None` drops the arm (unknown label or option).
    fn arm(self, entry: &str, env: &impl EnvSource) -> Option<Self> {
        // `name@MIN_P` pins the arm's request floor; `+flag` suffixes (`adaptive@0+tail7`) are the replay
        // harness's, the label keeps them
        let main = entry.split_once('+').map_or(entry, |(m, _)| m);
        // `~key=value` suffixes set constants of the adaptive policy for this arm alone
        // (`adaptive@0~step=0.3~explore=0`, `AdaptiveConfig::set_option`); an unknown key drops the arm
        let mut options = main.split('~');
        let main = options.next().unwrap_or(main);
        let (label, min_p) = match main.split_once('@') {
            Some((l, p)) => (l, p.parse::<f32>().ok()),
            None => (main, None),
        };
        let mut s = self;
        s.adaptive = None;
        s.request_min_p = min_p;
        s.apply_arm(label, options, env).then_some(s)
    }
    fn apply_arm(&mut self, label: &str, mut options: std::str::Split<'_, char>, env: &impl EnvSource) -> bool {
        if let Some(n) = label.strip_prefix("fixed").and_then(|n| n.parse::<usize>().ok()) {
            let n = n.clamp(2, MAX_T);
            self.max_t = (n + 2).min(MAX_T);
            self.mtp_max_t = n;
            self.suffix_min_match = 3;
            true
        } else if label == "adaptive" {
            self.max_t = MAX_T;
            self.mtp_max_t = MAX_T;
            self.suffix_min_match = 3;
            let mut cfg =
                super::super::original_spec_adaptive_env::from_environment(AdaptiveConfig::new(MAX_T, MAX_T - 1), env);
            if !options.all(|o| o.split_once('=').is_some_and(|(k, v)| cfg.set_option(k, v))) {
                return false;
            }
            self.adaptive = Some(cfg);
            true
        } else {
            false
        }
    }
    /// The same policy for a verifier that records windows only up to `cap` rows (a window graph did not fit in device memory): the
    /// widest window, the MTP chain and the adaptive policy's bounds are cut to it, everything else is unchanged.
    pub(crate) fn with_window_cap(mut self, cap: usize) -> Self {
        let cap = cap.clamp(1, MAX_T);
        self.max_t = self.max_t.min(cap);
        self.mtp_max_t = self.mtp_max_t.min(self.max_t);
        if let Some(a) = self.adaptive.as_mut() {
            a.max_t = a.max_t.min(self.max_t);
            a.max_drafts = a.max_drafts.min(a.max_t.saturating_sub(1));
        }
        self
    }
    /// Draft cap the engine shares with the controller's `DraftPreparation`.
    pub(crate) fn max_drafts(&self) -> usize {
        self.mtp_max_t.min(self.max_t).saturating_sub(1)
    }
    /// The width the MTP drafter is LOADED with: generate.cpp rewrites `o.spec` to the verify width (`min(spec+2, 8)`, line 1537)
    /// before `mtp.load(..., o.spec, ...)` (line 2610), so the drafter accepts every window the verifier runs (suffix drafts go up to
    /// `max_t`) while its own chain stays capped by `max_drafts()` (`set_max_drafts(S_mtp - 1)`). Loading it at `mtp_max_t` made every
    /// window wider than that fail `draft` (`T > max_t_`) with InvalidQwenShape.
    pub(crate) fn mtp_load_t(&self) -> usize {
        self.max_t
    }
    /// The one production call of `OriginalSpecController::new`.
    pub(crate) fn controller(&self) -> Result<OriginalSpecController> {
        OriginalSpecController::new(
            SpecConfig::new(
                self.max_t,
                self.mtp_max_t,
                self.max_context,
                self.vocabulary,
                self.suffix_min_match,
                self.coupled,
            )?
            .with_adaptive(self.adaptive)
            .with_nan_guard(self.nan_guard),
        )
    }
}

/// The produced-token and round counters of one served request, and why it stopped if a round decided that.
struct RoundTally {
    produced: usize,
    rounds: usize,
    stop: Option<ServeStop>,
}
/// generate.cpp's serve loop for one request: begin, then verify/commit, emit the committed
/// tokens, finish the round (draft + adaptive join + drain), repeat; `finish_request` waits the
/// last commit before anything reads the session. `emit` runs only AFTER the commit succeeded.
pub(crate) fn serve_request<E: OriginalSpecEngine>(
    controller: &mut OriginalSpecController,
    engine: &mut E,
    prompt: &[i32],
    max_new: usize,
    min_p: f32,
    eos: &[i32],
    mut emit: impl FnMut(&[i32]) -> Result<()>,
    mut cancel: impl FnMut() -> bool,
    mut clock_ms: impl FnMut() -> f64,
) -> std::result::Result<ServeOutcome, SpecError> {
    let begin_span = super::super::original_serve_profile::span("ctrl.begin_request");
    controller.begin_request(prompt, max_new, min_p, eos)?;
    drop(begin_span);
    let mut tally = RoundTally { produced: 0, rounds: 0, stop: None };
    let looped = serve_rounds(controller, engine, &mut tally, (&mut emit, &mut cancel, &mut clock_ms));
    if let Err(e) = looped {
        // Close the request best-effort (waits the last commit) so the controller is reusable
        // unless a restore/finish failure already marked it failed.
        let _ = controller.finish_request(engine);
        return Err(e);
    }
    controller.finish_request(engine)?;
    let RoundTally { produced, rounds, stop } = tally;
    let stop = stop.unwrap_or(if produced >= max_new { ServeStop::Length } else { ServeStop::Context });
    Ok(ServeOutcome { stop, produced, rounds })
}
fn serve_rounds<E: OriginalSpecEngine>(
    controller: &mut OriginalSpecController,
    engine: &mut E,
    tally: &mut RoundTally,
    (emit, cancel, clock_ms): (
        &mut impl FnMut(&[i32]) -> Result<()>,
        &mut impl FnMut() -> bool,
        &mut impl FnMut() -> f64,
    ),
) -> std::result::Result<(), SpecError> {
    while !controller.finished() {
        if !serve_round(controller, engine, tally, (&mut *emit, &mut *cancel, &mut *clock_ms))? {
            break;
        }
    }
    Ok(())
}
/// One verify/commit/emit/finish round; `false` when the controller had no round to run.
fn serve_round<E: OriginalSpecEngine>(
    controller: &mut OriginalSpecController,
    engine: &mut E,
    tally: &mut RoundTally,
    (emit, cancel, clock_ms): (
        &mut impl FnMut(&[i32]) -> Result<()>,
        &mut impl FnMut() -> bool,
        &mut impl FnMut() -> f64,
    ),
) -> std::result::Result<bool, SpecError> {
    let started = clock_ms();
    let vc_span = super::super::original_serve_profile::span("round.verify_commit");
    let Some(round) = controller.verify_commit(engine, &mut *cancel)? else { return Ok(false) };
    drop(vc_span);
    let emit_span = super::super::original_serve_profile::span("round.emit");
    let emitted = emit(round.tokens());
    drop(emit_span);
    tally.produced += round.tokens().len();
    tally.rounds += 1;
    if round.stopped_on_eos() {
        tally.stop = Some(ServeStop::Eos);
    }
    // A failed emit still finishes the round (drain + join) before reporting.
    let fr_span = super::super::original_serve_profile::span("round.finish");
    let finished = controller.finish_round(engine, round, || clock_ms() - started, &mut *cancel);
    drop(fr_span);
    emitted?;
    finished?;
    Ok(true)
}
pub(super) fn tr_port<T>(name: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let started = std::time::Instant::now();
    let r = f();
    if crate::bringup_trace_enabled() {
        let state = match &r {
            Ok(_) => "ok".to_string(),
            Err(e) => format!("ERR {e:?}"),
        };
        eprintln!(
            "DBG[{:.0}s] port.{name} {:.3}ms -> {state}",
            crate::qwen_forward::original_serve_stack::dbg_el(),
            started.elapsed().as_secs_f64() * 1e3
        );
    }
    r
}
impl<P: OriginalServePort> OriginalServePort for TracePort<P> {
    type Window = P::Window;
    type Seed = P::Seed;
    type TargetCheckpoint = P::TargetCheckpoint;
    type DraftCheckpoint = P::DraftCheckpoint;
    type Adaptive = P::Adaptive;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        tr_port("validate_current", || self.0.validate_current(consumed, input, position))
    }
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint> {
        tr_port("checkpoint_target", || self.0.checkpoint_target())
    }
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint> {
        tr_port("checkpoint_draft", || self.0.checkpoint_draft())
    }
    fn restore_target(&mut self, c: &Self::TargetCheckpoint) -> Result<()> {
        tr_port("restore_target", || self.0.restore_target(c))
    }
    fn restore_draft(&mut self, c: &Self::DraftCheckpoint) -> Result<()> {
        tr_port("restore_draft", || self.0.restore_draft(c))
    }
    fn apply_pending(&mut self) -> Result<()> {
        tr_port("apply_pending", || self.0.apply_pending())
    }
    fn run_window(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Self::Window> {
        crate::bringup_trace!(
            "DBG port.run_window position={position} inputs={inputs:?} consumed_len={}",
            consumed.len()
        );
        tr_port("run_window", || self.0.run_window(position, inputs, consumed))
    }
    fn validate_window(&self, window: &Self::Window, position: i64, inputs: &[i32]) -> Result<()> {
        tr_port("validate_window", || self.0.validate_window(window, position, inputs))
    }
    fn window_outputs<'a>(&self, window: &'a Self::Window) -> &'a [i32] {
        self.0.window_outputs(window)
    }
    fn commit_window(&mut self, window: &mut Self::Window, keep: usize) -> Result<()> {
        tr_port("commit_window", || self.0.commit_window(window, keep))
    }
    fn wait_commit(&mut self) -> Result<()> {
        tr_port("wait_commit", || self.0.wait_commit())
    }
    fn drain_window(&mut self, window: Self::Window) -> Result<()> {
        tr_port("drain_window", || self.0.drain_window(window))
    }
    fn discard_window(&mut self) -> Result<()> {
        tr_port("discard_window", || self.0.discard_window())
    }
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::Adaptive> {
        tr_port("begin_adaptation", || self.0.begin_adaptation(next_round))
    }
    fn join_adaptation(&mut self, work: Self::Adaptive) -> Result<()> {
        tr_port("join_adaptation", || self.0.join_adaptation(work))
    }
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()> {
        tr_port("stage_draft_history", || self.0.stage_draft_history(consumed, next))
    }
    #[allow(clippy::too_many_arguments)]
    fn draft_committed(
        &mut self,
        window: &Self::Window,
        position: i64,
        accepted_row: usize,
        outputs: &[i32],
        max_drafts: usize,
        min_p: f32,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        tr_port("draft_committed", || {
            self.0.draft_committed(window, position, accepted_row, outputs, max_drafts, min_p, coupled)
        })
    }
    fn drain_draft(&mut self) -> Result<()> {
        tr_port("drain_draft", || self.0.drain_draft())
    }
    #[allow(clippy::too_many_arguments)]
    fn draft_first(
        &mut self,
        seed: &Self::Seed,
        t: usize,
        cell: i64,
        token: i32,
        max_drafts: usize,
        min_p: f32,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        tr_port("draft_first", || self.0.draft_first(seed, t, cell, token, max_drafts, min_p, coupled))
    }
    fn drain_first(&mut self) -> Result<()> {
        tr_port("drain_first", || self.0.drain_first())
    }
}
