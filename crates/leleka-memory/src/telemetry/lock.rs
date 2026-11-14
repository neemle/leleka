//! Recording side of telemetry: the global state and published document behind locks, entry points the engine calls
//! as a request starts, delivers tokens, finishes or hits the NaN guard, and the /proc CPU readers and rate helpers.

use super::{
    Clock, CpuReading, Duration, EMA_ALPHA, Instant, LastRequest, Mutex, MutexGuard, PUBLISHED, Phase, ProcSource,
    RequestLine, SETTINGS, STATE, State, SystemClock, TierCounters, USER_HZ,
};

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

pub(super) fn with_state(f: impl FnOnce(&mut State)) {
    f(lock(&STATE).get_or_insert_with(State::default));
}

/// The last document the sampler published (JSON text).
pub fn published_telemetry() -> Option<String> {
    lock(&PUBLISHED).clone()
}

/// The settings the engine runs with now (context, prefill chunk, caches, workers...): rendered as `settings` in the
/// document.
pub fn set_settings(settings: serde_json::Value) {
    *lock(&SETTINGS) = Some(settings);
}

/// The context window the engine serves (tokens); constant until a reconfigure.
pub fn set_context_max(tokens: u64) {
    with_state(|s| s.context_max = tokens);
}

/// A request entered the engine with `prompt_tokens` in its prompt (the cache hit is known when it finishes; the
/// figures of the last finished request stay until then).
pub fn request_started(prompt_tokens: u64) {
    request_started_at(prompt_tokens, SystemClock.now());
}

/// [`request_started`] with the instant the request entered the engine, read by the caller from its own clock.
pub fn request_started_at(prompt_tokens: u64, at: Instant) {
    with_state(|s| {
        s.phase = Phase::Prefill;
        s.started = Some(at);
        s.first_token = None;
        s.produced_now = 0;
        s.prompt_now = prompt_tokens;
        s.context_live = prompt_tokens;
    });
}

/// Tokens were delivered: the first delivery ends the prefill phase.
pub fn tokens_delivered(count: u64) {
    tokens_delivered_at(count, SystemClock.now());
}

/// [`tokens_delivered`] with the instant of the delivery, read by the caller from its own clock.
pub fn tokens_delivered_at(count: u64, at: Instant) {
    with_state(|s| {
        if s.first_token.is_none() {
            s.first_token = Some(at);
            s.phase = Phase::Decode;
        }
        s.produced_now += count;
        s.context_live += count;
    });
}

/// The NaN guard retried a window whose logits or stage outputs were not finite from the round's checkpoint, and the
/// retry was good. `what` names it for the operator (position, rows, attempt, the error class); the last one is kept in
/// the document.
pub fn nan_guard_healed(what: &str) {
    with_state(|s| {
        s.nan_healed += 1;
        s.nan_last = Some(format!("healed: {what}"));
    });
}

/// The NaN guard gave up on a non-finite window (no retry left, or the checkpoint could not be restored): the request
/// fails as before.
pub fn nan_guard_unhealed(what: &str) {
    with_state(|s| {
        s.nan_unhealed += 1;
        s.nan_last = Some(format!("unhealed: {what}"));
    });
}

/// A request ended without numbers worth folding in (cancelled or failed): the engine is idle again.
pub fn request_aborted() {
    with_state(|s| {
        s.phase = Phase::Idle;
        s.started = None;
        s.first_token = None;
    });
}

impl State {
    /// Fold the prompt tokens this request really prefilled (not the reused ones) into the prefill rates.
    fn fold_prefill(&mut self, prefilled: u64, prompt_ms: f64) {
        if prefilled > 0 && prompt_ms > 0.0 {
            let rate = prefilled as f64 * 1e3 / prompt_ms;
            self.prefill_tokens += prefilled;
            self.prefill_ms += prompt_ms;
            self.last_prefill_tok_s = Some(rate);
            self.prefill_ema = Some(ema(self.prefill_ema, rate));
        }
    }

    /// Fold the tokens this request decoded into the decode rates.
    fn fold_decode(&mut self, produced: u64, decode_ms: f64) {
        if produced > 0 && decode_ms > 0.0 {
            let rate = produced as f64 * 1e3 / decode_ms;
            self.decode_tokens += produced;
            self.decode_ms += decode_ms;
            self.last_decode_tok_s = Some(rate);
            self.decode_ema = Some(ema(self.decode_ema, rate));
        }
    }
}

/// A request finished (any outcome that produced numbers): fold it into the lifetime figures.
pub fn request_finished(prompt_tokens: u64, reused_tokens: u64, produced: u64, prompt_ms: f64, decode_ms: f64) {
    with_state(|s| {
        s.phase = Phase::Idle;
        s.started = None;
        s.first_token = None;
        s.requests += 1;
        s.prompt_tokens += prompt_tokens;
        s.reused_tokens += reused_tokens;
        s.produced_tokens += produced;
        if reused_tokens > 0 {
            s.cache_hit_requests += 1;
        }
        s.last_prompt_tokens = prompt_tokens;
        s.last_reused_tokens = reused_tokens;
        s.last_produced_for_spec = produced;
        s.last_prefill_ms = prompt_ms;
        s.last_decode_ms = decode_ms;
        s.context_live = prompt_tokens + produced;
        s.fold_prefill(prompt_tokens.saturating_sub(reused_tokens), prompt_ms);
        s.fold_decode(produced, decode_ms);
    });
}

/// The engine's own account of the request that just finished: its id, the rounds the speculative loop ran and the
/// expert tier's counters (lifetime of the stack). Call after [`request_finished`].
pub fn request_detail(request_id: &str, rounds: u64, tier: Option<TierCounters>) {
    with_state(|s| {
        let produced = s.last_produced_for_spec;
        s.spec_rounds += rounds;
        s.spec_tokens += produced;
        s.last_request = Some(LastRequest {
            request_id: request_id.chars().take(64).collect(),
            prompt_tokens: s.last_prompt_tokens,
            reused_tokens: s.last_reused_tokens,
            produced_tokens: produced,
            rounds,
            tokens_per_round: (rounds > 0).then(|| (produced as f64 / rounds as f64 * 100.0).round() / 100.0),
            prefill_ms: s.last_prefill_ms,
            decode_ms: s.last_decode_ms,
        });
        if tier.is_some() {
            s.expert_tier = tier;
        }
    });
}

/// The share (percent, one decimal) of expert entries served from VRAM / over PCIe / by the CPU in one request: the
/// counters are the stack's lifetime, so it is the difference to the previous request (or all of them after a reload,
/// when they went back).
pub fn tier_shares(previous: Option<&TierCounters>, now: &TierCounters) -> (f64, f64, f64) {
    let base = previous.filter(|p| {
        now.vram_entries >= p.vram_entries && now.pcie_entries >= p.pcie_entries && now.cpu_entries >= p.cpu_entries
    });
    let (v, p, c) = match base {
        Some(b) => {
            (now.vram_entries - b.vram_entries, now.pcie_entries - b.pcie_entries, now.cpu_entries - b.cpu_entries)
        }
        None => (now.vram_entries, now.pcie_entries, now.cpu_entries),
    };
    let all = (v + p + c).max(1) as f64;
    let pct = |n: u64| (n as f64 * 1e3 / all).round() / 10.0;
    (pct(v), pct(p), pct(c))
}

/// The fields of the engine's one structured line per request (`engine.log`), keyed by the id the API gave the request
/// so that `leleka logs --request ID` joins it with the API's record. Pure, so its content and size are testable.
pub fn request_line_fields<'a>(r: &RequestLine<'a>) -> Vec<leleka_obs::Field<'a>> {
    use leleka_obs::V;
    let fresh = r.input_tokens.saturating_sub(r.reused_tokens);
    let rate = |tokens: u64, ms: f64| (tokens > 0 && ms > 0.0).then(|| (tokens as f64 * 1e4 / ms).round() / 10.0);
    let mut fields: Vec<leleka_obs::Field<'a>> = vec![
        ("rid", V::Str(r.request_id)),
        ("ptok", r.input_tokens.into()),
        ("ctok", r.reused_tokens.into()),
        ("otok", r.output_tokens.into()),
        ("rounds", r.rounds.into()),
        ("tok_per_round", (r.rounds > 0).then(|| (r.produced as f64 * 100.0 / r.rounds as f64).round() / 100.0).into()),
        ("pf_ms", V::Float((r.prefill_ms * 10.0).round() / 10.0)),
        ("dec_ms", V::Float((r.decode_ms * 10.0).round() / 10.0)),
        ("pf_tps", rate(fresh, r.prefill_ms).into()),
        ("dec_tps", rate(r.output_tokens, r.decode_ms).into()),
    ];
    if let Some((vram, pcie, cpu)) = r.shares {
        fields.extend([
            ("tier_vram_pct", V::Float(vram)),
            ("tier_pcie_pct", V::Float(pcie)),
            ("tier_cpu_pct", V::Float(cpu)),
        ]);
    }
    fields
}

pub(super) fn ema(previous: Option<f64>, value: f64) -> f64 {
    previous.map_or(value, |p| p + EMA_ALPHA * (value - p))
}

pub(super) fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

/// `/proc/self/stat`: utime and stime are fields 14 and 15 (counted after the parenthesised command name).
pub fn parse_self_stat_ticks(text: &str) -> Option<u64> {
    let rest = text.rsplit_once(')')?.1;
    let fields: Vec<&str> = rest.split_ascii_whitespace().collect();
    // after ")" the fields start at 3 (state); utime is 14, stime 15
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    Some(utime + stime)
}

/// `/proc/stat` first line: (busy, total) ticks over all CPUs.
pub fn parse_stat_cpu(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().next()?;
    let mut parts = line.split_ascii_whitespace();
    if parts.next()? != "cpu" {
        return None;
    }
    let values: Vec<u64> = parts.filter_map(|v| v.parse().ok()).collect();
    if values.len() < 4 {
        return None;
    }
    let idle = values[3] + values.get(4).copied().unwrap_or(0);
    let total: u64 = values.iter().take(8).sum();
    Some((total.saturating_sub(idle), total))
}

pub fn read_cpu(src: &(impl ProcSource + ?Sized)) -> Option<CpuReading> {
    let process_ticks = parse_self_stat_ticks(&src.read("/proc/self/stat").ok()?)?;
    let (system_busy, system_total) = parse_stat_cpu(&src.read("/proc/stat").ok()?)?;
    Some(CpuReading { process_ticks, system_busy, system_total })
}

/// Cores worth of CPU this process used between two readings, and the whole system's busy percentage.
pub fn cpu_usage(before: &CpuReading, after: &CpuReading, wall: Duration) -> (f64, f64) {
    let seconds = wall.as_secs_f64().max(1e-6);
    let process = after.process_ticks.saturating_sub(before.process_ticks) as f64 / USER_HZ / seconds;
    let total = after.system_total.saturating_sub(before.system_total);
    let busy = after.system_busy.saturating_sub(before.system_busy);
    let system = if total == 0 { 0.0 } else { 100.0 * busy as f64 / total as f64 };
    (process, system)
}

pub(super) fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| (part as f64 / whole as f64 * 1e4).round() / 1e4)
}

pub(super) fn lifetime_rate(tokens: u64, ms: f64) -> Option<f64> {
    (ms > 0.0).then(|| round1(tokens as f64 * 1e3 / ms))
}
