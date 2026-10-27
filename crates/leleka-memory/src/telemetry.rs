//! Runtime telemetry: what the operator watches while the engine serves. GPU load and VRAM (through a probe the
//! runtime supplies), host RAM and the process footprint, CPU cores in use, prefill and decode throughput, prefix-cache
//! hits and the context in use. Rendered as one JSON document (`published_telemetry`) that rides the runtime snapshot
//! (`Snapshot.telemetry_json`) to the gateway, `/v1/status` and `leleka status`.
//!
//! The serve loop calls the `record_*` functions (a mutex-guarded struct, no allocation); one sampler thread reads
//! `/proc` once a second and publishes. Everything that parses or computes is a pure function over fixtures.
use crate::{
    host::{ProcSource, RealProc},
    procfs,
};
use serde::Serialize;
use std::{
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Linux reports process CPU time in clock ticks of `USER_HZ`, which is 100 on every supported architecture.
const USER_HZ: f64 = 100.0;
/// Weight of the newest request in the running average of the throughput.
const EMA_ALPHA: f64 = 0.3;

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct GpuSample {
    pub index: u32,
    /// Percent of the last sample period in which any kernel ran (NVML `utilization.gpu`).
    pub util_pct: u32,
    /// Percent of the period the memory interface was reading or writing (NVML `utilization.memory`).
    pub mem_util_pct: u32,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub power_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    /// Core temperature in degrees Celsius.
    pub temp_c: Option<u32>,
    /// Board name as the driver reports it.
    pub name: Option<String>,
}

type GpuProbe = Box<dyn Fn() -> Option<GpuSample> + Send + Sync>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    #[default]
    Idle,
    Prefill,
    Decode,
}

#[derive(Debug, Default)]
struct State {
    phase: Phase,
    started: Option<Instant>,
    first_token: Option<Instant>,
    produced_now: u64,
    /// Prompt tokens of the request in flight.
    prompt_now: u64,
    /// Lifetime counters.
    requests: u64,
    cache_hit_requests: u64,
    prompt_tokens: u64,
    reused_tokens: u64,
    produced_tokens: u64,
    prefill_tokens: u64,
    prefill_ms: f64,
    decode_tokens: u64,
    decode_ms: f64,
    /// Last finished request.
    last_prompt_tokens: u64,
    last_reused_tokens: u64,
    last_prefill_tok_s: Option<f64>,
    last_decode_tok_s: Option<f64>,
    prefill_ema: Option<f64>,
    decode_ema: Option<f64>,
    context_live: u64,
    context_max: u64,
    /// Non-finite verify windows (upstream's NaN guard): retried from the round's checkpoint and then fine, or given up on.
    nan_healed: u64,
    nan_unhealed: u64,
    nan_last: Option<String>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static PUBLISHED: Mutex<Option<String>> = Mutex::new(None);
static SETTINGS: Mutex<Option<serde_json::Value>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn with_state(f: impl FnOnce(&mut State)) {
    f(lock(&STATE).get_or_insert_with(State::default));
}

/// The last document the sampler published (JSON text).
pub fn published_telemetry() -> Option<String> {
    lock(&PUBLISHED).clone()
}

/// The settings the engine runs with now (context, prefill chunk, caches, workers...): rendered as `settings` in the document.
pub fn set_settings(settings: serde_json::Value) {
    *lock(&SETTINGS) = Some(settings);
}

/// The context window the engine serves (tokens); constant until a reconfigure.
pub fn set_context_max(tokens: u64) {
    with_state(|s| s.context_max = tokens);
}

/// A request entered the engine with `prompt_tokens` in its prompt (the cache hit is known when it finishes; the figures of the last finished request stay until then).
pub fn request_started(prompt_tokens: u64) {
    with_state(|s| {
        s.phase = Phase::Prefill;
        s.started = Some(Instant::now());
        s.first_token = None;
        s.produced_now = 0;
        s.prompt_now = prompt_tokens;
        s.context_live = prompt_tokens;
    });
}

/// Tokens were delivered: the first delivery ends the prefill phase.
pub fn tokens_delivered(count: u64) {
    with_state(|s| {
        if s.first_token.is_none() {
            s.first_token = Some(Instant::now());
            s.phase = Phase::Decode;
        }
        s.produced_now += count;
        s.context_live += count;
    });
}

/// The NaN guard retried a window whose logits or stage outputs were not finite from the round's checkpoint, and the retry was good.
/// `what` names it for the operator (position, rows, attempt, the error class); the last one is kept in the document.
pub fn nan_guard_healed(what: &str) {
    with_state(|s| {
        s.nan_healed += 1;
        s.nan_last = Some(format!("healed: {what}"));
    });
}

/// The NaN guard gave up on a non-finite window (no retry left, or the checkpoint could not be restored): the request fails as before.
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
        s.context_live = prompt_tokens + produced;
        let prefilled = prompt_tokens.saturating_sub(reused_tokens);
        if prefilled > 0 && prompt_ms > 0.0 {
            let rate = prefilled as f64 * 1e3 / prompt_ms;
            s.prefill_tokens += prefilled;
            s.prefill_ms += prompt_ms;
            s.last_prefill_tok_s = Some(rate);
            s.prefill_ema = Some(ema(s.prefill_ema, rate));
        }
        if produced > 0 && decode_ms > 0.0 {
            let rate = produced as f64 * 1e3 / decode_ms;
            s.decode_tokens += produced;
            s.decode_ms += decode_ms;
            s.last_decode_tok_s = Some(rate);
            s.decode_ema = Some(ema(s.decode_ema, rate));
        }
    });
}

fn ema(previous: Option<f64>, value: f64) -> f64 {
    previous.map_or(value, |p| p + EMA_ALPHA * (value - p))
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

/// Process and system CPU time read at one instant.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuReading {
    /// utime + stime of this process, in clock ticks.
    pub process_ticks: u64,
    /// Sum of all non-idle and all system ticks (`/proc/stat` first line).
    pub system_busy: u64,
    pub system_total: u64,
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

pub fn read_cpu(src: &dyn ProcSource) -> Option<CpuReading> {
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

#[derive(Debug, Serialize)]
struct Ram {
    total_mib: u64,
    available_mib: u64,
    process_rss_mib: u64,
    process_pinned_mib: u64,
    swap_used_mib: u64,
}

#[derive(Debug, Serialize)]
struct Cpu {
    cores: u32,
    process_busy_cores: f64,
    system_busy_pct: f64,
}

#[derive(Debug, Serialize)]
struct Rates {
    prefill_tok_s_last: Option<f64>,
    prefill_tok_s_avg: Option<f64>,
    prefill_tok_s_lifetime: Option<f64>,
    decode_tok_s_last: Option<f64>,
    decode_tok_s_avg: Option<f64>,
    decode_tok_s_lifetime: Option<f64>,
    /// While a request is decoding: tokens delivered so far over the time since its first token.
    decode_tok_s_live: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Cache {
    requests: u64,
    hit_requests: u64,
    hit_ratio: Option<f64>,
    prompt_tokens: u64,
    reused_tokens: u64,
    token_hit_ratio: Option<f64>,
    last_prompt_tokens: u64,
    last_reused_tokens: u64,
}

#[derive(Debug, Serialize)]
struct NanGuard {
    healed_windows: u64,
    unhealed_windows: u64,
    last: Option<String>,
}

#[derive(Debug, Serialize)]
struct Context {
    live_tokens: u64,
    max_tokens: u64,
    used_pct: Option<f64>,
}

/// The request in flight, while there is one.
#[derive(Debug, Serialize)]
struct LiveRequest {
    prompt_tokens: u64,
    generated_tokens: u64,
    elapsed_s: f64,
}

#[derive(Debug, Serialize)]
struct Document {
    version: u32,
    ts_ms: u64,
    uptime_s: u64,
    phase: Phase,
    request: Option<LiveRequest>,
    gpu: Option<GpuSample>,
    ram: Option<Ram>,
    cpu: Option<Cpu>,
    throughput: Rates,
    cache: Cache,
    context: Context,
    nan_guard: NanGuard,
    settings: Option<serde_json::Value>,
}

fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| (part as f64 / whole as f64 * 1e4).round() / 1e4)
}

fn lifetime_rate(tokens: u64, ms: f64) -> Option<f64> {
    (ms > 0.0).then(|| round1(tokens as f64 * 1e3 / ms))
}

/// Everything the sampler measured this tick.
pub struct Measured {
    pub now_ms: u64,
    pub uptime_s: u64,
    pub gpu: Option<GpuSample>,
    pub meminfo: procfs::MemInfo,
    pub status: procfs::ProcStatus,
    pub cores: u32,
    pub cpu: Option<(f64, f64)>,
}

fn render(state: &State, measured: &Measured) -> String {
    let mib = |bytes: Option<u64>| bytes.map_or(0, |b| b >> 20);
    let ram = measured.meminfo.mem_total.map(|total| Ram {
        total_mib: total >> 20,
        available_mib: mib(measured.meminfo.mem_available),
        process_rss_mib: mib(measured.status.vm_rss),
        process_pinned_mib: mib(measured.status.vm_pin),
        swap_used_mib: measured.meminfo.swap_total.unwrap_or(0).saturating_sub(measured.meminfo.swap_free.unwrap_or(0)) >> 20,
    });
    let live_rate = match (state.phase, state.first_token) {
        (Phase::Decode, Some(first)) if state.produced_now > 1 => {
            let secs = first.elapsed().as_secs_f64();
            (secs > 0.05).then(|| round1(state.produced_now as f64 / secs))
        }
        _ => None,
    };
    let document = Document {
        version: 1,
        ts_ms: measured.now_ms,
        uptime_s: measured.uptime_s,
        phase: state.phase,
        request: state.started.filter(|_| state.phase != Phase::Idle).map(|started| LiveRequest {
            prompt_tokens: state.prompt_now,
            generated_tokens: state.produced_now,
            elapsed_s: (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        }),
        gpu: measured.gpu.clone(),
        ram,
        cpu: measured.cpu.map(|(process, system)| Cpu {
            cores: measured.cores,
            process_busy_cores: round1(process),
            system_busy_pct: round1(system),
        }),
        throughput: Rates {
            prefill_tok_s_last: state.last_prefill_tok_s.map(round1),
            prefill_tok_s_avg: state.prefill_ema.map(round1),
            prefill_tok_s_lifetime: lifetime_rate(state.prefill_tokens, state.prefill_ms),
            decode_tok_s_last: state.last_decode_tok_s.map(round1),
            decode_tok_s_avg: state.decode_ema.map(round1),
            decode_tok_s_lifetime: lifetime_rate(state.decode_tokens, state.decode_ms),
            decode_tok_s_live: live_rate,
        },
        cache: Cache {
            requests: state.requests,
            hit_requests: state.cache_hit_requests,
            hit_ratio: ratio(state.cache_hit_requests, state.requests),
            prompt_tokens: state.prompt_tokens,
            reused_tokens: state.reused_tokens,
            token_hit_ratio: ratio(state.reused_tokens, state.prompt_tokens),
            last_prompt_tokens: state.last_prompt_tokens,
            last_reused_tokens: state.last_reused_tokens,
        },
        context: Context {
            live_tokens: state.context_live,
            max_tokens: state.context_max,
            used_pct: ratio(state.context_live, state.context_max).map(|r| (r * 1e4).round() / 1e2),
        },
        nan_guard: NanGuard { healed_windows: state.nan_healed, unhealed_windows: state.nan_unhealed, last: state.nan_last.clone() },
        settings: lock(&SETTINGS).clone(),
    };
    serde_json::to_string(&document).unwrap_or_default()
}

/// Render the current document from the recorded state and one measurement (public for tests and for a one-shot read).
pub fn render_now(measured: &Measured) -> String {
    let guard = lock(&STATE);
    match guard.as_ref() {
        Some(state) => render(state, measured),
        None => render(&State::default(), measured),
    }
}

pub struct Sampler {
    stop: Arc<AtomicBool>,
}

impl Sampler {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Start the once-a-second sampler over the real `/proc`. `gpu_probe` reads the device (NVML); `None` reports no GPU block.
pub fn start(gpu_probe: Option<GpuProbe>, period: Duration) -> Sampler {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let spawned = std::thread::Builder::new().name("leleka-telemetry".into()).spawn(move || {
        let src = RealProc;
        let began = Instant::now();
        let cores = std::thread::available_parallelism().map_or(0, |n| n.get() as u32);
        let mut previous = read_cpu(&src).map(|reading| (reading, Instant::now()));
        while !flag.load(Ordering::Acquire) {
            std::thread::sleep(period);
            let now = Instant::now();
            let reading = read_cpu(&src);
            let cpu = match (&previous, &reading) {
                (Some((before, at)), Some(after)) => Some(cpu_usage(before, after, now.duration_since(*at))),
                _ => None,
            };
            if let Some(reading) = reading {
                previous = Some((reading, now));
            }
            let measured = Measured {
                now_ms: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64),
                uptime_s: began.elapsed().as_secs(),
                gpu: gpu_probe.as_ref().and_then(|probe| probe()),
                meminfo: procfs::parse_meminfo(&src.read("/proc/meminfo").unwrap_or_default()),
                status: procfs::parse_status(&src.read("/proc/self/status").unwrap_or_default()),
                cores,
                cpu,
            };
            let text = render_now(&measured);
            *lock(&PUBLISHED) = Some(text);
        }
    });
    if spawned.is_err() {
        stop.store(true, Ordering::Release);
    }
    Sampler { stop }
}

#[cfg(test)]
mod tests {
    use super::*;

    static SERIAL: Mutex<()> = Mutex::new(());

    fn measured() -> Measured {
        Measured {
            now_ms: 1,
            uptime_s: 5,
            gpu: Some(GpuSample { index: 0, util_pct: 91, mem_util_pct: 40, vram_used_mib: 30000, vram_total_mib: 32607, power_w: Some(480.0), sm_clock_mhz: Some(2900), temp_c: Some(61), name: Some("NVIDIA GeForce RTX 5090".into()) }),
            meminfo: procfs::parse_meminfo("MemTotal: 125829120 kB\nMemAvailable: 70000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"),
            status: procfs::parse_status("VmRSS:\t55000000 kB\nVmPin:\t3000000 kB\n"),
            cores: 32,
            cpu: Some((7.4, 31.0)),
        }
    }

    #[test]
    fn self_stat_survives_a_command_name_with_spaces_and_parentheses() {
        let line = "123 (a b) c) S 1 2 3 4 5 6 7 8 9 10 250 50 0 0 20 0 1 0";
        assert_eq!(parse_self_stat_ticks(line), Some(300));
        assert_eq!(parse_self_stat_ticks("garbage"), None);
    }

    #[test]
    fn system_cpu_counts_idle_and_iowait_as_not_busy() {
        let (busy, total) = parse_stat_cpu("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\n").unwrap();
        assert_eq!((busy, total), (150, 1000));
        let before = CpuReading { process_ticks: 1000, system_busy: 0, system_total: 0 };
        let after = CpuReading { process_ticks: 1740, system_busy: 150, system_total: 1000 };
        let (process, system) = cpu_usage(&before, &after, Duration::from_secs(1));
        assert!((process - 7.4).abs() < 1e-9 && (system - 15.0).abs() < 1e-9, "{process} {system}");
    }

    #[test]
    fn the_nan_guard_reports_each_healed_and_unhealed_window() {
        let _serial = lock(&SERIAL);
        *lock(&STATE) = None;
        let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
        assert_eq!((doc["nan_guard"]["healed_windows"].as_u64(), doc["nan_guard"]["unhealed_windows"].as_u64()), (Some(0), Some(0)));
        assert!(doc["nan_guard"]["last"].is_null());
        nan_guard_healed("position 4096, 4 rows, retry 1 of 2: NonFinite");
        nan_guard_healed("position 4100, 2 rows, retry 1 of 2: NonFinite");
        nan_guard_unhealed("position 8000, 4 rows, retry 2 of 2: NonFinite");
        let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
        assert_eq!((doc["nan_guard"]["healed_windows"].as_u64(), doc["nan_guard"]["unhealed_windows"].as_u64()), (Some(2), Some(1)));
        assert_eq!(doc["nan_guard"]["last"], "unhealed: position 8000, 4 rows, retry 2 of 2: NonFinite");
        *lock(&STATE) = None;
    }

    #[test]
    fn requests_fold_into_rates_cache_and_context() {
        let _serial = lock(&SERIAL);
        *lock(&STATE) = None;
        set_context_max(262_144);
        request_started(100_000);
        tokens_delivered(4);
        request_finished(100_000, 80_000, 400, 4_000.0, 4_000.0);
        request_started(101_000);
        request_finished(101_000, 0, 200, 20_000.0, 2_000.0);
        let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
        assert_eq!(doc["phase"], "idle");
        assert_eq!(doc["cache"]["requests"], 2);
        assert_eq!(doc["cache"]["hit_requests"], 1);
        assert_eq!(doc["cache"]["hit_ratio"], 0.5);
        // 100000+101000 prompt tokens, 80000 reused
        assert_eq!(doc["cache"]["token_hit_ratio"], 0.398);
        // prefill: 20000 tokens in 4000 ms = 5000/s, then 101000 in 20000 ms = 5050/s
        assert_eq!(doc["throughput"]["prefill_tok_s_last"], 5050.0);
        assert_eq!(doc["throughput"]["decode_tok_s_last"], 100.0);
        assert_eq!(doc["throughput"]["decode_tok_s_lifetime"], 100.0);
        assert_eq!(doc["context"]["live_tokens"], 101_200);
        assert_eq!(doc["context"]["max_tokens"], 262_144);
        assert_eq!(doc["gpu"]["util_pct"], 91);
        assert_eq!(doc["gpu"]["temp_c"], 61);
        assert_eq!(doc["gpu"]["name"], "NVIDIA GeForce RTX 5090");
        assert!(doc["request"].is_null(), "no request in flight after the last one finished");
        assert_eq!(doc["ram"]["total_mib"], 122_880);
        assert_eq!(doc["cpu"]["process_busy_cores"], 7.4);
    }

    #[test]
    fn a_request_in_flight_is_reported_with_its_progress() {
        let _serial = lock(&SERIAL);
        *lock(&STATE) = None;
        request_started(5_000);
        tokens_delivered(3);
        tokens_delivered(4);
        let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
        assert_eq!(doc["phase"], "decode");
        assert_eq!(doc["request"]["prompt_tokens"], 5_000);
        assert_eq!(doc["request"]["generated_tokens"], 7);
        assert!(doc["request"]["elapsed_s"].as_f64().unwrap() >= 0.0);
        request_aborted();
        let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
        assert!(doc["request"].is_null());
    }

    #[test]
    fn an_empty_state_renders_nulls_not_zeros_for_unmeasured_rates() {
        let _serial = lock(&SERIAL);
        *lock(&STATE) = None;
        let doc: serde_json::Value = serde_json::from_str(&render_now(&measured())).unwrap();
        assert!(doc["throughput"]["decode_tok_s_last"].is_null());
        assert!(doc["cache"]["hit_ratio"].is_null());
        assert!(doc["context"]["used_pct"].is_null());
    }
}
