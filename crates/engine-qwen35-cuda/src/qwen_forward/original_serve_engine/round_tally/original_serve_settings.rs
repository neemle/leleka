//! OriginalServeSettings: the speculative window policy of a served request (mode17 defaults, `LELEKA_SPEC_*` and
//! `LELEKA_SPEC_ARMS` overrides, adaptive or fixed window, window cap), and `serve_request`, the per-request loop.
//! The loop runs begin, verify/commit, emit, finish round until the request stops; `emit` runs only after the commit.

use super::{
    ADAPTIVE_DEFAULT, AdaptiveConfig, EnvSource, MAX_T, NanGuard, OriginalServeSettings, OriginalSpecController,
    OriginalSpecEngine, Result, RoundTally, ServeOutcome, ServeStop, SpecConfig, SpecContext, SpecError, SpecWindow,
    serve_rounds,
};

impl OriginalServeSettings {
    pub(crate) fn mode17(context: SpecContext, vocabulary: u32, coupled: bool) -> Self {
        const SPEC: usize = 4;
        const SUFFIX: usize = 3;
        Self {
            max_t: (SPEC + 2).min(MAX_T),
            mtp_max_t: SPEC,
            max_context: context.max_context,
            serving_cells: context.serving_cells,
            vocabulary,
            suffix_min_match: SUFFIX,
            coupled,
            adaptive: None,
            nan_guard: NanGuard::off(),
            trace_rounds: false,
            trace_stats: false,
            suffix_sparse_reset: true,
            request_min_p: None,
        }
    }
    /// Mode17 with the operator's overrides from the environment (read once per stack):
    /// `LELEKA_SPEC` (the Original's `--spec`: MTP window, verify windows up to `spec + 2`, at most 8),
    /// `LELEKA_SPEC_MTP_MAX_T` (`--mtp-max-t`, 0 = spec), `LELEKA_SPEC_SUFFIX` (`--suffix-draft`, 0 = off), and
    /// `LELEKA_SPEC_ADAPTIVE=on` (adaptive window; widest window `LELEKA_SPEC_ADAPTIVE_MAX_T`, default 8 rows, MTP
    /// chain up
    /// to `max_t - 1` drafts). Unset = mode17 exactly.
    pub(crate) fn from_environment(context: SpecContext, vocabulary: u32, coupled: bool, env: &impl EnvSource) -> Self {
        let num = |name: &str| env.get(name).and_then(|v| v.trim().parse::<usize>().ok());
        let mut s = Self::mode17(context, vocabulary, coupled);
        s.nan_guard = NanGuard::from_environment(env);
        let decode = crate::settings::DecodeSettings::from_source(env);
        (s.trace_rounds, s.trace_stats) = (decode.spec_trace, decode.spec_stats);
        s.suffix_sparse_reset = decode.suffix_reset_sparse;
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
            s.adaptive = Some(super::super::super::original_spec_adaptive_env::from_environment(
                AdaptiveConfig::new(max_t, max_t - 1),
                env,
            ));
        }
        s
    }
    /// Adaptive window or the fixed mode17 window: an explicit `LELEKA_SPEC_ADAPTIVE` (`on`/`1`/`yes` or
    /// `off`/`0`/`no`) decides; otherwise
    /// a fixed `LELEKA_SPEC=N` means the fixed window and nothing set means [`ADAPTIVE_DEFAULT`].
    pub(crate) fn adaptive_wanted(explicit: Option<&str>, fixed_spec_set: bool) -> bool {
        match explicit {
            Some("on" | "1" | "yes") => true,
            Some("off" | "0" | "no") => false,
            _ => !fixed_spec_set && ADAPTIVE_DEFAULT,
        }
    }
    /// `LELEKA_SPEC_ARMS=fixed3,fixed4,fixed6,adaptive`: named window policies one process can switch between per
    /// request (an
    /// A/B inside one model load, same tier and caches). `fixedN` is the Original's `--spec N` (suffix 3), `adaptive`
    /// the
    /// adaptive window; the verifier is built for the widest arm. Empty when unset.
    pub(crate) fn arms_from_environment(
        context: SpecContext,
        vocabulary: u32,
        coupled: bool,
        env: &impl EnvSource,
    ) -> Vec<(String, Self)> {
        let Some(list) = env.get("LELEKA_SPEC_ARMS") else { return Vec::new() };
        let base = Self::from_environment(context, vocabulary, coupled, env);
        let mut arms = Vec::new();
        for entry in list.split(',').map(str::trim).filter(|l| !l.is_empty()) {
            if let Some(arm) = base.arm(entry, env) {
                arms.push((entry.to_owned(), arm));
            }
        }
        arms
    }
    /// One `LELEKA_SPEC_ARMS` entry; `None` drops the arm (unknown label or option).
    pub(super) fn arm(self, entry: &str, env: &impl EnvSource) -> Option<Self> {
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
    pub(super) fn apply_arm(
        &mut self,
        label: &str,
        mut options: std::str::Split<'_, char>,
        env: &impl EnvSource,
    ) -> bool {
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
            let mut cfg = super::super::super::original_spec_adaptive_env::from_environment(
                AdaptiveConfig::new(MAX_T, MAX_T - 1),
                env,
            );
            if !options.all(|o| o.split_once('=').is_some_and(|(k, v)| cfg.set_option(k, v))) {
                return false;
            }
            self.adaptive = Some(cfg);
            true
        } else {
            false
        }
    }
    /// The same policy for a verifier that records windows only up to `cap` rows (a window graph did not fit in device
    /// memory): the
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
    /// The width the MTP drafter is LOADED with: generate.cpp rewrites `o.spec` to the verify width (`min(spec+2, 8)`,
    /// line 1537)
    /// before `mtp.load(..., o.spec, ...)` (line 2610), so the drafter accepts every window the verifier runs (suffix
    /// drafts go up to
    /// `max_t`) while its own chain stays capped by `max_drafts()` (`set_max_drafts(S_mtp - 1)`). Loading it at
    /// `mtp_max_t` made every
    /// window wider than that fail `draft` (`T > max_t_`) with InvalidQwenShape.
    #[cfg(test)]
    pub(crate) fn mtp_load_t(&self) -> usize {
        self.max_t
    }
    /// The one production call of `OriginalSpecController::new`.
    pub(crate) fn controller(&self) -> Result<OriginalSpecController> {
        OriginalSpecController::new(
            SpecConfig::new(
                SpecWindow { max_t: self.max_t, mtp_max_t: self.mtp_max_t },
                SpecContext { max_context: self.max_context, serving_cells: self.serving_cells },
                self.vocabulary,
                self.suffix_min_match,
                self.coupled,
            )?
            .with_adaptive(self.adaptive)
            .with_nan_guard(self.nan_guard)
            .with_trace(self.trace_rounds, self.trace_stats)
            .with_sparse_suffix_reset(self.suffix_sparse_reset),
        )
    }
}
/// The part of a request the speculative serve loop reads: prompt, new-token budget, draft confidence floor and stop
/// tokens.
#[derive(Clone, Copy)]
pub(crate) struct SpeculativeRequest<'a> {
    pub(crate) prompt: &'a [i32],
    pub(crate) max_new: usize,
    pub(crate) min_p: f32,
    pub(crate) eos: &'a [i32],
}

impl<'a> SpeculativeRequest<'a> {
    /// The speculative view of a validated serve request: its prompt, budget, draft floor and stop tokens.
    pub(crate) fn from_request(request: &'a crate::qwen_forward::original_serve_request::ServeRequest) -> Self {
        Self { prompt: &request.prompt, max_new: request.max_new, min_p: request.spec_min_p, eos: &request.eos }
    }
}

/// The three hooks of the serve loop: emit the committed tokens, poll cancellation, read the clock in milliseconds.
pub(crate) struct ServeCallbacks<Emit, Cancel, ClockMs> {
    pub(crate) emit: Emit,
    pub(crate) cancel: Cancel,
    pub(crate) clock_ms: ClockMs,
}

/// generate.cpp's serve loop for one request: begin, then verify/commit, emit the committed
/// tokens, finish the round (draft + adaptive join + drain), repeat; `finish_request` waits the
/// last commit before anything reads the session. `emit` runs only AFTER the commit succeeded.
pub(crate) fn serve_request<E: OriginalSpecEngine>(
    controller: &mut OriginalSpecController,
    engine: &mut E,
    request: SpeculativeRequest<'_>,
    callbacks: ServeCallbacks<impl FnMut(&[i32]) -> Result<()>, impl FnMut() -> bool, impl FnMut() -> f64>,
) -> std::result::Result<ServeOutcome, SpecError> {
    let SpeculativeRequest { prompt, max_new, min_p, eos } = request;
    let ServeCallbacks { mut emit, mut cancel, mut clock_ms } = callbacks;
    let begin_span = super::super::super::original_serve_profile::span("ctrl.begin_request");
    controller.begin_request(prompt, max_new, min_p, eos)?;
    drop(begin_span);
    let mut tally = RoundTally { produced: 0, rounds: 0, stop: None };
    let looped = serve_rounds(controller, engine, &mut tally, (&mut emit, &mut cancel, &mut clock_ms));
    if let Err(e) = looped {
        // Close the request best-effort (waits the last commit) so the controller is reusable
        // unless a restore/finish failure already marked it failed. When that close itself fails the last commit was
        // never waited for, which is what the teardown of the device owners can then race with (STRA-507).
        if let Err(error) = controller.finish_request(engine) {
            eprintln!("leleka-serve finish after a cancelled round: {error:?}; the last commit was not waited for");
        }
        return Err(e);
    }
    controller.finish_request(engine)?;
    let RoundTally { produced, rounds, stop } = tally;
    let stop = stop.unwrap_or(if produced >= max_new { ServeStop::Length } else { ServeStop::Context });
    Ok(ServeOutcome { stop, produced, rounds })
}
