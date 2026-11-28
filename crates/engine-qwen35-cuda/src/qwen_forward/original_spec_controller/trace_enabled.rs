//! Settings of the speculative controller: NanGuard (non-finite window retry policy and its injection), SpecConfig
//! (window, context, suffix and adaptive options), the round accessors, and the `LELEKA_SPEC_TRACE/STATS` switches
//! (`with_trace`).

use super::{
    AdaptiveConfig, CommittedRound, Error, MAX_T, NanGuard, Result, SpecConfig, SpecContext, SpecError, SpecWindow,
};

impl From<Error> for SpecError {
    fn from(e: Error) -> Self {
        Self::Forward(e)
    }
}
impl NanGuard {
    /// Whether an unset switch means on. Off until the replay with the guard on showed no change of normal output.
    pub(crate) const DEFAULT_ON: bool = false;
    pub(crate) const DEFAULT_RETRIES: u32 = 2;
    pub(crate) const fn off() -> Self {
        Self { retries: 0, inject_at: 0, inject_times: 0 }
    }
    pub(crate) const fn with_retries(retries: u32) -> Self {
        Self { retries, inject_at: 0, inject_times: 0 }
    }
    /// The injection (tests and the live proof): the `at`-th checked window fails `times` times in a row.
    pub(crate) const fn with_injection(mut self, at: u64, times: u32) -> Self {
        self.inject_at = at;
        self.inject_times = times;
        self
    }
    fn parse_switch(switch: Option<&str>) -> std::result::Result<bool, String> {
        Ok(match switch.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") => Self::DEFAULT_ON,
            Some("on" | "1" | "yes" | "true") => true,
            Some("off" | "0" | "no" | "false") => false,
            Some(other) => return Err(format!("LELEKA_ORIGINAL_SERVE_NAN_GUARD={other}: expected on or off")),
        })
    }
    fn parse_retries(retries: Option<&str>) -> std::result::Result<u32, String> {
        Ok(match retries.map(str::trim).filter(|v| !v.is_empty()) {
            None => Self::DEFAULT_RETRIES,
            Some(v) => v
                .parse::<u32>()
                .ok()
                .filter(|&n| n <= 8)
                .ok_or_else(|| format!("LELEKA_ORIGINAL_SERVE_NAN_GUARD_RETRIES={v}: expected 0..=8"))?,
        })
    }
    fn parse_injection(v: &str) -> std::result::Result<(u64, u32), String> {
        let (at, times) = match v.split_once('x') {
            Some((a, k)) => (a, k),
            None => (v, "1"),
        };
        let bad = || format!("LELEKA_ORIGINAL_SERVE_NAN_INJECT={v}: expected n or nxK");
        Ok((
            at.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(bad)?,
            times.parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(bad)?,
        ))
    }
    /// From the three values; a malformed one is refused with its name (a guard that silently differs from what the
    /// operator wrote is worse than none).
    pub(crate) fn parse(
        switch: Option<&str>,
        retries: Option<&str>,
        inject: Option<&str>,
    ) -> std::result::Result<Self, String> {
        let on = Self::parse_switch(switch)?;
        let retries = Self::parse_retries(retries)?;
        let mut guard = if on { Self::with_retries(retries) } else { Self::off() };
        if let Some(v) = inject.map(str::trim).filter(|v| !v.is_empty()) {
            let (at, times) = Self::parse_injection(v)?;
            guard = guard.with_injection(at, times);
        }
        Ok(guard)
    }
    /// Read once per stack from the captured environment; a malformed value is reported, the guard keeps its default.
    pub(crate) fn from_environment(env: &impl crate::settings::EnvSource) -> Self {
        let get = |k: &str| env.get(k);
        Self::parse(
            get("LELEKA_ORIGINAL_SERVE_NAN_GUARD").as_deref(),
            get("LELEKA_ORIGINAL_SERVE_NAN_GUARD_RETRIES").as_deref(),
            get("LELEKA_ORIGINAL_SERVE_NAN_INJECT").as_deref(),
        )
        .unwrap_or_else(|why| {
            eprintln!("leleka-serve nan-guard: {why}; the guard keeps its default");
            if Self::DEFAULT_ON { Self::with_retries(Self::DEFAULT_RETRIES) } else { Self::off() }
        })
    }
    /// The injected failure applies to window number `window` (1-based, per controller) on attempt `attempt` (0-based).
    pub(super) fn injects(&self, window: u64, attempt: u32) -> bool {
        self.retries > 0 && self.inject_at == window && attempt < self.inject_times
    }
}
impl SpecConfig {
    pub(crate) fn new(
        window: SpecWindow,
        context: SpecContext,
        vocabulary: u32,
        suffix_min_match: usize,
        coupled: bool,
    ) -> Result<Self> {
        let SpecWindow { max_t, mtp_max_t } = window;
        let SpecContext { max_context, serving_cells } = context;
        if !(1..=MAX_T).contains(&max_t) || !context.is_servable() || vocabulary == 0 || vocabulary > 262144 {
            return Err(Error::InvalidDimension);
        }
        // Original --mtp-max-t<=0 means S; public usize zero carries that case.
        let mtp_t = if mtp_max_t == 0 { max_t } else { mtp_max_t.min(max_t) };
        Ok(Self {
            max_t,
            mtp_t,
            max_context,
            serving_cells,
            vocabulary,
            suffix_min_match,
            coupled,
            adaptive: None,
            nan_guard: NanGuard::off(),
            trace_rounds: false,
            trace_stats: false,
            suffix_sparse_reset: true,
        })
    }
    /// `new` for the context of an unconfigured process (262144 serving cells).
    #[cfg(test)]
    pub(crate) fn new_trained(
        window: SpecWindow,
        max_context: i64,
        vocabulary: u32,
        suffix_min_match: usize,
        coupled: bool,
    ) -> Result<Self> {
        Self::new(window, SpecContext::trained(max_context), vocabulary, suffix_min_match, coupled)
    }
    /// `LELEKA_SPEC_TRACE` (one `DBG spec-trace` line per timed round: width, source, accepted, round ms, the policy's
    /// expectation) and `LELEKA_SPEC_STATS` (one `DBG spec-stats` line per request: rounds, tokens per round, T and
    /// accepted histograms, ms per T).
    pub(crate) fn with_trace(mut self, rounds: bool, stats: bool) -> Self {
        self.trace_rounds = rounds;
        self.trace_stats = stats;
        self
    }
    /// `LELEKA_SUFFIX_RESET` (default sparse; `full` clears the whole prompt-lookup table on every reset).
    pub(crate) fn with_sparse_suffix_reset(mut self, sparse: bool) -> Self {
        self.suffix_sparse_reset = sparse;
        self
    }
    pub(crate) fn with_nan_guard(mut self, guard: NanGuard) -> Self {
        self.nan_guard = guard;
        self
    }
    /// Select the adaptive window policy (`max_t` is the widest verify window, `mtp_t - 1` the longest MTP chain).
    pub(crate) fn with_adaptive(mut self, adaptive: Option<AdaptiveConfig>) -> Self {
        self.adaptive = adaptive.map(|mut a| {
            a.max_t = a.max_t.min(self.max_t);
            a.max_drafts = a.max_drafts.min(self.mtp_t.saturating_sub(1)).min(a.max_t.saturating_sub(1));
            a
        });
        self
    }
}
impl<V, A> CommittedRound<V, A> {
    pub(crate) fn tokens(&self) -> &[i32] {
        &self.outputs[..self.emitted]
    }
    pub(crate) fn offered(&self) -> usize {
        self.t - 1
    }
    pub(crate) fn accepted(&self) -> usize {
        self.accepted
    }
    pub(crate) fn committed_input_rows(&self) -> usize {
        self.accepted + 1
    }
    pub(crate) fn used_lookup(&self) -> bool {
        self.from_lookup
    }
    pub(crate) fn stopped_on_eos(&self) -> bool {
        self.eos
    }
    pub(crate) fn position(&self) -> i64 {
        self.position
    }
}
