//! Runtime telemetry: what the operator watches while the engine serves. GPU load and VRAM (through a probe the
//! runtime supplies), host RAM and the process footprint, CPU cores in use, prefill and decode throughput, prefix-cache
//! hits and the context in use. Rendered as one JSON document (`published_telemetry`) that rides the runtime snapshot
//! (`Snapshot.telemetry_json`) to the gateway, `/v1/status` and `leleka status`.
//!
//! The serve loop calls the `record_*` functions (a mutex-guarded struct, no allocation); one sampler thread reads
//! `/proc` once a second and publishes. Everything that parses or computes is a pure function over fixtures.
use crate::{host::ProcSource, procfs};
use leleka_obs::time::{Clock, SystemClock};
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
    /// Memory clock in MHz.
    pub mem_clock_mhz: Option<u32>,
    /// PCIe traffic of the last NVML sampling window, KiB/s (what the expert tier's PCIe leg and KV streaming cost).
    pub pcie_tx_kb_s: Option<u32>,
    pub pcie_rx_kb_s: Option<u32>,
    /// NVML clocks-throttle-reasons bit mask: why the driver holds the clocks down (0: it does not).
    pub throttle_reasons: Option<u64>,
    pub power_limits: PowerLimits,
    /// The enforced power limit is far below the board's normal one; `null` when the driver does not say. The sampler
    /// fills it in.
    pub power_capped: Option<bool>,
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
    last_produced_for_spec: u64,
    last_prefill_ms: f64,
    last_decode_ms: f64,
    last_prefill_tok_s: Option<f64>,
    last_decode_tok_s: Option<f64>,
    prefill_ema: Option<f64>,
    decode_ema: Option<f64>,
    context_live: u64,
    context_max: u64,
    /// Non-finite verify windows (upstream's NaN guard): retried from the round's checkpoint and then fine, or given up
    /// on.
    nan_healed: u64,
    nan_unhealed: u64,
    nan_last: Option<String>,
    /// Whether the capped-power-limit episode that is running was already reported.
    power_cap: CapEpisode,
    /// Speculative decode: verified rounds and the tokens they committed (lifetime), and the last request's own ratio.
    spec_rounds: u64,
    spec_tokens: u64,
    last_request: Option<LastRequest>,
    /// The expert tier's counters as of the last finished request (lifetime of the stack, so a delta is a request's
    /// share).
    expert_tier: Option<TierCounters>,
}

/// What the engine knows about the request that finished last, keyed by the id the API gave it.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct LastRequest {
    pub request_id: String,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub produced_tokens: u64,
    pub rounds: u64,
    pub tokens_per_round: Option<f64>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

/// Counters of the ranked VRAM expert tier: entries served from VRAM, over PCIe and by the CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TierCounters {
    pub groups: u64,
    pub vram_entries: u64,
    pub pcie_entries: u64,
    pub cpu_entries: u64,
    pub adaptations: u64,
    pub swaps: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static PUBLISHED: Mutex<Option<String>> = Mutex::new(None);
static SETTINGS: Mutex<Option<serde_json::Value>> = Mutex::new(None);

/// What the engine says about one finished request in its own log line.
pub struct RequestLine<'a> {
    pub request_id: &'a str,
    pub input_tokens: u64,
    pub reused_tokens: u64,
    pub output_tokens: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// Tokens the speculative rounds committed (the stop token included) and the rounds that did.
    pub produced: u64,
    pub rounds: u64,
    pub shares: Option<(f64, f64, f64)>,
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

/// Speculative decode as the operator reads it: committed tokens per verified round (1.0 would be no gain from
/// drafting).
#[derive(Debug, Serialize)]
struct Spec {
    rounds: u64,
    tokens: u64,
    tokens_per_round: Option<f64>,
}

/// The expert tier's lifetime counters and its VRAM share.
#[derive(Debug, Serialize)]
struct Tier {
    #[serde(flatten)]
    counters: TierCounters,
    vram_ratio: Option<f64>,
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
    spec: Spec,
    expert_tier: Option<Tier>,
    last_request: Option<LastRequest>,
    settings: Option<serde_json::Value>,
}

/// Everything the sampler measured this tick.
pub struct Measured {
    /// The monotonic reading this tick was taken at; the request clocks of the document are measured against it.
    pub at: Instant,
    pub now_ms: u64,
    pub uptime_s: u64,
    pub gpu: Option<GpuSample>,
    pub meminfo: procfs::MemInfo,
    pub status: procfs::ProcStatus,
    pub cores: u32,
    pub cpu: Option<(f64, f64)>,
}

pub struct Sampler {
    stop: Arc<AtomicBool>,
}

#[cfg(test)]
mod tests;

mod lock;
pub use lock::*;
mod power_cap;
use power_cap::CapEpisode;
pub use power_cap::PowerLimits;
mod render;
pub use render::*;
