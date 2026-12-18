//! One sample of the process, as the status page sees it, and the blocks the page is told when it joins.
//!
//! Every field of [`Sample`] is a number, a boolean or an enum, and every name the page shows is a [`Label`],
//! which only the server's own configuration and the driver can build. That is the construction that keeps a
//! prompt, an answer, a tool argument, a key, a path, a client address or a session tag out of what the page is
//! sent: there is no field a string from a request could be put into, and a label keeps a fixed alphabet. The
//! figures the engine publishes arrive as JSON and each is read through `as_u64`/`as_f64`, so a member that is
//! not a number reads as unknown instead of passing through.
//!
//! A figure the engine does not report is `None` and stays `None`: the page draws a gap and says "not reported".
//! Nothing here is estimated or filled with a zero, because a zero on this page is a measurement and a gap is
//! the absence of one. What this build cannot report is listed in [`gaps`].
use serde::Serialize;

use super::{
    engine_read::{elapsed_ms, flags_of, num, read_engine, read_last, system_of},
    ring::WINDOW_SECS,
};
use crate::app::AppState;
use crate::worker::WorkerState;

/// The longest a name shown on the page keeps; a longer one is cut to this.
const LABEL_MAX: usize = 64;
/// What the page says for a server configured without a model name.
const NO_MODEL: &str = "unknown";
/// What the page says for a figure this build cannot read. It is a word, never a number, so it cannot be
/// mistaken for a measurement of zero.
pub const NOT_REPORTED: &str = "not reported";

/// A name the page may show. [`Label::configured`] and [`Label::named`] are the only ways to build one, and both
/// keep a fixed alphabet, so nothing a client sent can become a label.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Label(String);

impl Label {
    /// The model this server was configured with (`None`: it has none). Characters outside `A-Za-z0-9._-` are
    /// dropped, and a name left empty by that is `unknown`.
    pub fn configured(name: Option<&str>) -> Self {
        Self::keep(name, NO_MODEL, false)
    }

    /// A name the machine, the driver or the engine reports (a board name, an OS, a serving profile). Spaces are
    /// kept as one space each and everything outside `A-Za-z0-9._- ` is dropped, so a path never survives as one.
    pub fn named(name: Option<&str>) -> Self {
        Self::keep(name, NOT_REPORTED, true)
    }

    /// The word for a figure no source reports.
    ///
    /// (A Label defaults to that word, so a struct holding one cannot silently show an empty name.)
    pub fn absent() -> Self {
        Self(NOT_REPORTED.to_owned())
    }

    fn keep(name: Option<&str>, when_empty: &str, spaces: bool) -> Self {
        let mut kept = String::new();
        for c in name.unwrap_or_default().chars() {
            if kept.len() >= LABEL_MAX {
                break;
            }
            if let Some(keep) = kept_char(c, spaces, &kept) {
                kept.push(keep);
            }
        }
        while kept.ends_with(' ') {
            kept.pop();
        }
        Self(if kept.is_empty() { when_empty.to_owned() } else { kept })
    }
}

/// The one character a name keeps, or nothing when it is dropped. The alphabet is fixed, which is what makes a
/// path, a URL or a message of somebody else's words unable to survive as a name on the page.
fn kept_char(c: char, spaces: bool, kept: &str) -> Option<char> {
    if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
        return Some(c);
    }
    (spaces && (c == ' ' || c == '\t') && !kept.is_empty() && !kept.ends_with(' ')).then_some(' ')
}

impl Default for Label {
    fn default() -> Self {
        Self::absent()
    }
}

/// Where the engine's serve loop says it is. The word is the engine's own (`telemetry.phase`); anything else,
/// including an engine that reports nothing, is `unknown`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Unknown,
    Idle,
    Prefill,
    Decode,
}

impl Phase {
    pub(super) fn of(word: Option<&str>) -> Self {
        match word {
            Some("idle") => Self::Idle,
            Some("prefill") => Self::Prefill,
            Some("decode") => Self::Decode,
            _ => Self::Unknown,
        }
    }
}

/// One second of the process. A figure the server does not have is `None`, which the page draws as a gap.
/// The default is a sample that measured nothing, which the parts of a sample are built on top of.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Sample {
    /// Wall-clock milliseconds of the sample, so the charts can place it on a 30-minute axis.
    pub at_ms: u64,
    /// Whether the service would take a request now (the same answer `/ready` gives).
    pub ready: bool,
    /// Where the engine is: `ready`, `starting`, `unloaded`, `failed`, ...
    pub worker: WorkerState,
    /// Seconds since this API process started, and since the engine process did.
    pub uptime_s: u64,
    pub engine_uptime_s: Option<u64>,
    /// Commands waiting in the engine queue, and the places it has.
    pub queue_used: u64,
    pub queue_capacity: u64,
    /// Requests admitted to the gateway that are not generating yet.
    pub queued: u64,
    /// A generation is running, and for how long it has.
    pub generating: bool,
    pub generating_ms: u64,
    /// The phase the engine's own serve loop reports, and what the request in flight has reached so far.
    pub phase: Phase,
    pub live_prompt_tokens: Option<u64>,
    pub live_generated_tokens: Option<u64>,
    /// The prompt tokens the prefix cache has already given the request in flight. The engine reports them for
    /// the request that finished, not for the one running, so this is `None` until it does (see [`gaps`]).
    pub live_cached_tokens: Option<u64>,
    pub live_elapsed_s: Option<f64>,
    /// Tokens per second as the delta of the engine's own counters over the time between two of its samples:
    /// these move while a request runs and are 0 when nothing is being produced. `None` is a rate no source
    /// in this build reports (see [`gaps`]), which the page draws as a gap rather than as zero.
    pub decode_tps: Option<f64>,
    pub prefill_tps: Option<f64>,
    /// The context the engine holds, against the largest it accepts, and whether it is the context of a live
    /// request or one the engine is keeping between requests.
    pub context_tokens: Option<u64>,
    pub context_max: Option<u64>,
    pub context_live: bool,
    /// The last finished generation: its prompt, the tokens the prefix cache gave back, and the rate that
    /// reuse reached for it and over the last minute.
    pub prompt_tokens: Option<u64>,
    pub reused_tokens: Option<u64>,
    pub reuse_rate: Option<f64>,
    pub reuse_rate_min: Option<f64>,
    pub last_prefill_tps: Option<f64>,
    pub last_decode_tps: Option<f64>,
    /// The prefix cache: what it holds, what it may hold, and what it has answered.
    pub cache_nodes: Option<u64>,
    pub cache_blocks: Option<u64>,
    pub cache_used_mib: Option<u64>,
    pub cache_budget_mib: Option<u64>,
    pub cache_hits: Option<u64>,
    pub cache_shared_hits: Option<u64>,
    pub cache_misses: Option<u64>,
    pub cache_evicted: Option<u64>,
    pub cache_requests: Option<u64>,
    pub cache_hit_requests: Option<u64>,
    pub cache_token_hit_ratio: Option<f64>,
    /// The age of the oldest and the newest cached entry. The engine does not report them yet.
    pub cache_oldest_age_s: Option<u64>,
    pub cache_newest_age_s: Option<u64>,
    /// GPU memory: the whole, the part in use, and the part free. The split of the used part into weights, KV and
    /// state, prefix cache and working buffers is not reported; the page says so rather than drawing a guess.
    pub vram_total_mib: Option<u64>,
    pub vram_used_mib: Option<u64>,
    pub vram_free_mib: Option<u64>,
    /// Host memory: the whole, what the OS says is available, what is in use, and what this engine holds.
    pub ram_total_mib: Option<u64>,
    pub ram_free_mib: Option<u64>,
    pub ram_used_mib: Option<u64>,
    pub process_rss_mib: Option<u64>,
    /// What the rest of the machine holds: the RAM in use minus what this engine holds resident. Derived
    /// from two reported figures rather than measured apart; the engine's pinned memory is part of its
    /// resident set, so it is not subtracted twice.
    pub ram_other_mib: Option<u64>,
    pub process_pinned_mib: Option<u64>,
    pub swap_total_mib: Option<u64>,
    pub swap_used_mib: Option<u64>,
    /// The GPU over the last sampling second: the mean of the reads taken in it and the highest of them.
    pub gpu_power_w: Option<f64>,
    pub gpu_power_max_w: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub gpu_clock_mhz: Option<f64>,
    pub gpu_util_pct: Option<f64>,
    pub gpu_mem_util_pct: Option<f64>,
    pub pcie_tx_kib_s: Option<f64>,
    pub pcie_rx_kib_s: Option<f64>,
    /// The ranked expert tier: where the entries of the last request were served from, and the share from VRAM.
    pub expert_vram_ratio: Option<f64>,
    pub expert_vram_entries: Option<u64>,
    pub expert_pcie_entries: Option<u64>,
    pub expert_cpu_entries: Option<u64>,
    /// CPU: the whole machine's busy percentage and the cores worth of time the engine used.
    pub cpu_system_pct: Option<f64>,
    pub cpu_process_cores: Option<f64>,
    /// Totals since this process started: requests, prompt tokens, generated tokens, reused tokens.
    pub requests_total: Option<u64>,
    pub prompt_tokens_total: Option<u64>,
    pub generated_tokens_total: Option<u64>,
    pub reused_tokens_total: Option<u64>,
    /// The share of the last whole minute the engine was busy, in percent.
    pub busy_pct: Option<f64>,
    /// The requests that finished in the last whole minute. Zero is a measurement: a quiet minute is quiet.
    pub requests_min: Option<u64>,
}

/// The engine mode flags that change how the numbers are to be read. Every one is a number or a fixed word from
/// the engine's own `telemetry.settings`; nothing here is a path or a free-text message.
#[derive(Clone, Debug, Default, Serialize)]
pub struct EngineFlags {
    pub prefill_capacity: Option<u64>,
    pub kv_resident: Option<u64>,
    pub cpu_workers: Option<u64>,
    pub spec_min_p: Option<f64>,
    pub prefix_tail: Label,
    pub prefix_block_tokens: Option<u64>,
    pub prefix_retention_min: Option<u64>,
    pub conversation_cache: Option<bool>,
}

/// What the machine is (criterion 14): read once when the service starts, sent in the first message. A value no
/// source on this operating system reports is the word `not reported`, never a zero.
#[derive(Clone, Debug, Default, Serialize)]
pub struct System {
    pub gpu_name: Label,
    pub vram_total_mib: Option<u64>,
    pub driver: Label,
    pub cuda: Label,
    pub compute: Label,
    pub power_enforced_w: Option<f64>,
    pub power_default_w: Option<f64>,
    pub power_max_w: Option<f64>,
    pub pcie_gen: Option<u64>,
    pub pcie_width: Option<u64>,
    pub cpu_model: Label,
    pub cores_logical: Option<u64>,
    pub cores_physical: Option<u64>,
    pub cores_allowed: Option<u64>,
    pub ram_total_mib: Option<u64>,
    pub swap_total_mib: Option<u64>,
    pub os: Label,
    pub kernel: Label,
}

/// What the page is told once, when its socket opens: which service it is looking at, which model and profile it
/// runs, and what the machine is.
#[derive(Clone, Debug, Serialize)]
pub struct Header {
    pub service: &'static str,
    pub version: &'static str,
    pub model: Label,
    pub ready: bool,
    pub uptime_s: u64,
    pub context_max: Option<u64>,
    pub queue_capacity: u64,
    /// The window the charts show, in seconds.
    pub window_s: u64,
    /// The serving profile this process was started with (`LELEKA_PROFILE`), and the quantisation of the loaded
    /// weights as a fixed word.
    pub profile: Label,
    pub quantisation: Label,
    pub context_native: Option<u64>,
    pub concurrency_serving: Option<u64>,
    pub engine_uptime_s: Option<u64>,
    pub service_uptime_s: Option<u64>,
    /// How long the model took to load and in what phases. The supervisor and the engine log these; neither
    /// publishes them as a figure, so they are `None` until the engine reports them.
    pub load_time_s: Option<f64>,
    pub flags: EngineFlags,
    pub system: System,
    /// What this build cannot report, in the words the page shows. Fixed words only, and the page repeats them
    /// rather than leaving a reader to guess which gap is a missing counter and which is an idle engine.
    pub gaps: &'static [&'static str],
}

/// The places the engine queue has, and the commands waiting in it (0 with no engine attached).
fn queue(state: &AppState) -> (u64, u64) {
    state.engine.client.as_ref().map_or((0, 0), |engine| (engine.queue_used() as u64, engine.queue_capacity() as u64))
}

/// One sample of `state` as it is at this instant. The rates are not filled here: they are the delta of the
/// engine's counters between two of its samples, which only the sampler can see across samples (`rates.rs`).
pub async fn sample(state: &AppState) -> Sample {
    let ready = crate::app::inference_ready(state).await;
    let worker = *state.engine.worker.read().await;
    let document = state.model.memory.telemetry_status();
    let prefix = state.model.prefix_cache.status();
    let (queue_used, queue_capacity) = queue(state);
    let generating_ms = elapsed_ms(worker.metrics.active_since);
    let busy = generating_ms != 0 || worker.metrics.active_since.is_some();
    let mut out = Sample {
        at_ms: state.services.clock.unix_time().as_millis() as u64,
        ready,
        worker: worker.state,
        uptime_s: crate::app::uptime_s(state),
        queue_used,
        queue_capacity,
        queued: lifecycle_queued(state, busy),
        generating: busy,
        generating_ms,
        context_max: worker.max_context.or(worker.known_max_context).map(|v| v as u64),
        ..Sample::default()
    };
    read_engine(&mut out, &document, &prefix);
    read_last(&mut out, worker.metrics.last_done);
    out.context_live = busy;
    out
}

/// Requests admitted to the gateway that are not generating yet.
fn lifecycle_queued(state: &AppState, busy: bool) -> u64 {
    state.lifecycle.snapshot().generation_jobs.saturating_sub(usize::from(busy)) as u64
}

/// The identity block the page is sent when its socket opens.
pub async fn header(state: &AppState) -> Header {
    let ready = crate::app::inference_ready(state).await;
    let worker = *state.engine.worker.read().await;
    let document = state.model.memory.telemetry_status();
    let (_, queue_capacity) = queue(state);
    let context = worker.max_context.or(worker.known_max_context).map(|v| v as u64);
    Header {
        service: "leleka-control-plane",
        version: env!("CARGO_PKG_VERSION"),
        model: Label::configured(state.model.name.as_deref()),
        ready,
        uptime_s: crate::app::uptime_s(state),
        context_max: context,
        queue_capacity,
        window_s: WINDOW_SECS,
        profile: Label::named(crate::env_settings::serving_profile().as_deref()),
        quantisation: Label::absent(),
        context_native: context,
        concurrency_serving: Some(crate::app::SERVING_SLOTS),
        engine_uptime_s: num(&document, "uptime_s"),
        service_uptime_s: crate::app::supervisor_uptime_s(),
        load_time_s: None,
        flags: flags_of(&document),
        system: system_of(state, &document),
        gaps: gaps(),
    }
}

/// What this build cannot report, in the words the page shows. It is a list for the reader of the page and of
/// this file, not data the page is sent: every one of these is a counter the engine has to add.
pub fn gaps() -> &'static [&'static str] {
    &[
        "vram weights resident",
        "vram KV and state",
        "vram working buffers",
        "ram expert bank",
        "prefix cache entry ages",
        "model load time and its phases",
        "prefill tokens processed so far in this request",
        "prompt tokens the prefix cache has already given the request in flight",
        "per-core CPU load on Windows",
        "GPU driver version on Windows",
        "CUDA version and compute capability",
        "PCIe generation and width",
        "model archive size on disk",
        "quantisation of the loaded weights",
        "the class of the client a request came from",
    ]
}
