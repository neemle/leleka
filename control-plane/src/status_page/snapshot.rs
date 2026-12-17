//! One sample of the process, as the status page sees it.
//!
//! Every field of [`Sample`] is a number, a boolean or an enum, and the one name the page shows is a [`Label`],
//! which only the server's own configuration can build. That is the construction that keeps a prompt, an answer,
//! a tool argument, a key, a path, a client address or a session tag out of what the page is sent: there is no
//! field a string from a request could be put into. The figures the engine publishes arrive as JSON, and each is
//! read through `as_u64`/`as_f64`, so a member that is not a number reads as unknown instead of passing through.
use serde::Serialize;
use serde_json::Value;

use super::ring::WINDOW_SECS;
use crate::app::AppState;
use crate::worker::WorkerState;

/// The longest a name shown on the page keeps; a longer one is cut to this.
const LABEL_MAX: usize = 64;
/// What the page says for a server configured without a model name.
const NO_MODEL: &str = "unknown";
/// Bytes in a mebibyte: the unit the page shows the prefix cache and the host RAM in.
const MIB: u64 = 1_048_576;

/// A name the page may show. [`Label::configured`] is the only way to build one, and it keeps a fixed
/// alphabet, so nothing a client sent can become a label.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Label(String);

impl Label {
    /// The model this server was configured with (`None`: it has none). Characters outside
    /// `A-Za-z0-9._-` are dropped, and a name left empty by that is `unknown`.
    pub fn configured(name: Option<&str>) -> Self {
        let kept: String = name
            .unwrap_or_default()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
            .take(LABEL_MAX)
            .collect();
        Self(if kept.is_empty() { NO_MODEL.to_owned() } else { kept })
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
    pub uptime_s: u64,
    /// Commands waiting in the engine queue, and the places it has.
    pub queue_used: u64,
    pub queue_capacity: u64,
    /// Requests admitted to the gateway that are not generating yet.
    pub queued: u64,
    /// A generation is running, and for how long it has.
    pub generating: bool,
    pub generating_ms: u64,
    /// The context the engine holds, against the largest it accepts.
    pub context_tokens: Option<u64>,
    pub context_max: Option<u64>,
    /// The last finished generation: its prompt, the tokens the prefix cache gave back, and the rate that
    /// reuse reached.
    pub prompt_tokens: Option<u64>,
    pub reused_tokens: Option<u64>,
    pub reuse_rate: Option<f64>,
    /// Prefill and decode tokens per second of that same generation.
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    /// The prefix cache: blocks it holds, the MiB it uses of the MiB it may use, and its hits and misses.
    pub cache_blocks: Option<u64>,
    pub cache_used_mib: Option<u64>,
    pub cache_budget_mib: Option<u64>,
    pub cache_hits: Option<u64>,
    pub cache_misses: Option<u64>,
    /// Host RAM the operating system says is available, and the GPU's power, temperature and SM clock.
    pub ram_free_mib: Option<u64>,
    pub gpu_power_w: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub gpu_clock_mhz: Option<f64>,
}

/// What the page is told once, when its socket opens: which service it is looking at.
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
}

/// The host and engine figures of the engine's last telemetry document. Each is read as a number, so a
/// member that is a string, an object or null reads as unknown.
#[derive(Clone, Copy, Default)]
struct Host {
    context_tokens: Option<u64>,
    context_max: Option<u64>,
    ram_free_mib: Option<u64>,
    gpu_power_w: Option<f64>,
    gpu_temp_c: Option<f64>,
    gpu_clock_mhz: Option<f64>,
}

fn num(object: &Value, at: &str) -> Option<u64> {
    object.get(at).and_then(Value::as_u64)
}

fn float(object: &Value, at: &str) -> Option<f64> {
    object.get(at).and_then(Value::as_f64).filter(|value| value.is_finite())
}

fn from_telemetry(document: &Value) -> Host {
    Host {
        context_tokens: num(&document["context"], "live_tokens"),
        context_max: num(&document["context"], "max_tokens"),
        ram_free_mib: num(&document["ram"], "available_mib"),
        gpu_power_w: float(&document["gpu"], "power_w"),
        gpu_temp_c: float(&document["gpu"], "temp_c"),
        gpu_clock_mhz: float(&document["gpu"], "sm_clock_mhz"),
    }
}

/// Reuse of one generation's prompt by the prefix cache, as a fraction of it.
fn reuse_rate(prompt: Option<u64>, reused: Option<u64>) -> Option<f64> {
    match (prompt, reused) {
        (Some(prompt), Some(reused)) if prompt > 0 => {
            Some((reused.min(prompt) as f64 / prompt as f64 * 1000.0).round() / 1000.0)
        }
        _ => None,
    }
}

/// The seconds a generation has been running, or 0 while none is.
fn elapsed_ms(since: Option<std::time::Instant>) -> u64 {
    since.map_or(0, |start| start.elapsed().as_millis().min(u64::MAX as u128) as u64)
}

/// The places the engine queue has, and the commands waiting in it (0 with no engine attached).
fn queue(state: &AppState) -> (u64, u64) {
    state.engine.client.as_ref().map_or((0, 0), |engine| (engine.queue_used() as u64, engine.queue_capacity() as u64))
}

/// The part of a sample that comes from the engine's telemetry, the prefix cache and the generation that
/// finished last. What none of them answers stays `None`, which the page draws as a gap.
fn measured(host: &Host, last: Option<crate::metrics::GenerationSummary>, prefix: &Value) -> Sample {
    Sample {
        context_tokens: host.context_tokens,
        context_max: host.context_max,
        prompt_tokens: last.map(|done| done.prompt_tokens),
        reused_tokens: last.and_then(|done| done.reused_tokens),
        reuse_rate: reuse_rate(last.map(|done| done.prompt_tokens), last.and_then(|done| done.reused_tokens)),
        prefill_tps: last.and_then(|done| crate::metrics::token_rate(done.prompt_tokens, done.prefill_ms)),
        decode_tps: last.and_then(|done| done.decode_tokens_per_second),
        cache_blocks: num(prefix, "blocks"),
        cache_used_mib: prefix.get("used_bytes").and_then(Value::as_u64).map(|bytes| bytes / MIB),
        cache_budget_mib: prefix.get("budget_bytes").and_then(Value::as_u64).map(|bytes| bytes / MIB),
        cache_hits: num(&prefix["stats"], "hits"),
        cache_misses: num(&prefix["stats"], "misses"),
        ram_free_mib: host.ram_free_mib,
        gpu_power_w: host.gpu_power_w,
        gpu_temp_c: host.gpu_temp_c,
        gpu_clock_mhz: host.gpu_clock_mhz,
        ..Sample::default()
    }
}

/// One sample of `state` as it is at this instant.
pub async fn sample(state: &AppState) -> Sample {
    let ready = crate::app::inference_ready(state).await;
    let worker = *state.engine.worker.read().await;
    let host = from_telemetry(&state.model.memory.telemetry_status());
    let lifecycle = state.lifecycle.snapshot();
    let (queue_used, queue_capacity) = queue(state);
    let generating_ms = elapsed_ms(worker.metrics.active_since);
    let busy = generating_ms != 0 || worker.metrics.active_since.is_some();
    Sample {
        at_ms: state.services.clock.unix_time().as_millis() as u64,
        ready,
        worker: worker.state,
        uptime_s: crate::app::uptime_s(state),
        queue_used,
        queue_capacity,
        queued: lifecycle.generation_jobs.saturating_sub(usize::from(busy)) as u64,
        generating: busy,
        generating_ms,
        context_max: host.context_max.or(worker.max_context.or(worker.known_max_context).map(|v| v as u64)),
        ..measured(&host, worker.metrics.last_done, &state.model.prefix_cache.status())
    }
}

/// The identity block the page is sent when its socket opens.
pub async fn header(state: &AppState) -> Header {
    let ready = crate::app::inference_ready(state).await;
    let worker = *state.engine.worker.read().await;
    let (_, queue_capacity) = queue(state);
    Header {
        service: "leleka-control-plane",
        version: env!("CARGO_PKG_VERSION"),
        model: Label::configured(state.model.name.as_deref()),
        ready,
        uptime_s: crate::app::uptime_s(state),
        context_max: worker.max_context.or(worker.known_max_context).map(|v| v as u64),
        queue_capacity,
        window_s: WINDOW_SECS,
    }
}
