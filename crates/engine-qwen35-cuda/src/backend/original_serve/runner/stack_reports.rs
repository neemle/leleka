//! The stack configuration and the reports around it: GPU probe, start-up facts, error classes, the per-request
//! log line and the offline capture of served requests.

use super::{
    Admission, BackendError, ErrorCode, ForwardError, GenerationRequest, GpuProbe, LoadPhase, Ordering,
    ModelBinding, OriginalServeOptions, OriginalServeStack, PREFIX_SUMMARY, PREFIX_SUMMARY_HEADS, PrefixTail,
    ServeFailure, Shared,
    StackConfig, Usage, exhausted, invalid, load_failure,
};

/// The telemetry sampler's view of the GPU: NVML when `libnvidia-ml` loads, otherwise polling `nvidia-smi` (WSL2,
/// containers without the management library), otherwise nothing (the document then has no `gpu` block).
pub(super) fn gpu_probe(ordinal: u32) -> Option<GpuProbe> {
    match leleka_cuda_driver::nvml::Nvml::open(ordinal) {
        Some(nvml) => Some(Box::new(move || {
            nvml.sample().map(|s| leleka_memory::telemetry::GpuSample {
                index: s.index,
                util_pct: s.util_pct,
                mem_util_pct: s.mem_util_pct,
                vram_used_mib: s.vram_used_mib,
                vram_total_mib: s.vram_total_mib,
                power_w: s.power_w,
                sm_clock_mhz: s.sm_clock_mhz,
                temp_c: s.temp_c,
                name: s.name,
                mem_clock_mhz: s.mem_clock_mhz,
                pcie_tx_kb_s: s.pcie_tx_kb_s,
                pcie_rx_kb_s: s.pcie_rx_kb_s,
                throttle_reasons: s.throttle_reasons,
                power_limits: power_limits(s.power_limits),
                power_capped: None,
            })
        })),
        None => leleka_memory::smi::probe(ordinal),
    }
}

fn power_limits(nvml: leleka_cuda_driver::nvml::NvmlPowerLimits) -> leleka_memory::telemetry::PowerLimits {
    let leleka_cuda_driver::nvml::NvmlPowerLimits { enforced_w, default_w, max_w } = nvml;
    leleka_memory::telemetry::PowerLimits { enforced_w, default_w, max_w }
}

fn prefix_config(
    prefix: &super::super::PrefixCacheOptions,
    serve: &crate::settings::ServeSettings,
    kv: &crate::settings::KvSettings,
) -> crate::qwen_forward::original_serve_stack::PrefixConfig {
    use crate::qwen_forward::original_serve_stack::{PrefixBudget, PrefixConfig, TailMode};
    let mut prefix_config = PrefixConfig {
        tail: match prefix.tail {
            PrefixTail::Off => TailMode::Off,
            PrefixTail::Prompt => TailMode::Prompt,
            PrefixTail::Reply => TailMode::Reply,
        },
        budget: match prefix.budget_bytes {
            None => PrefixBudget::Auto,
            Some(0) => PrefixBudget::Off,
            Some(bytes) => PrefixBudget::Bytes(bytes),
        },
        block_tokens: prefix.block_tokens,
        defer_decode_tail: serve.prefix_park_async,
        ..PrefixConfig::auto()
    }
    .with_retention(kv.prefix_retention_s);
    if let Some(seconds) = prefix.retention_s {
        prefix_config.policy.retention_ms = seconds.saturating_mul(1000);
    }
    prefix_config
}

/// The serve stack's configuration for these settings (everything except the weights, which stay loaded), over the
/// engine's memory services, the operator settings of the engine and the kernels of the bound model.
pub(super) fn stack_config(
    options: &OriginalServeOptions,
    context_tokens: u32,
    (memory, binding): (&leleka_memory::MemoryServices, &ModelBinding),
) -> Result<StackConfig, BackendError> {
    let mut config = options_config(options, context_tokens, binding.settings())?;
    config.expert_tier = config.expert_tier.for_kernel_set(binding.serving().kernel_set);
    Ok(StackConfig { memory: memory.clone(), ..config })
}

fn options_config(
    options: &OriginalServeOptions,
    context_tokens: u32,
    settings: &crate::settings::Settings,
) -> Result<StackConfig, BackendError> {
    let mut config = StackConfig::new(i64::from(context_tokens), settings);
    if let Some(capacity) = options.prefill_capacity {
        config.capacity = capacity;
    }
    if let Some(workers) = options.cpu_workers {
        config.cpu_workers = workers;
    }
    config.rt_directory = options.mtp_rt_directory.clone();
    if let Some(format) = options.kv_format {
        config.kv_format = format;
    }
    if let Some(cells) = options.kv_resident {
        config.kv_resident = cells;
    }
    config.conversation = options.conversation(&settings.kv);
    if let Some(prefix) = options.prefix_cache.as_ref() {
        config.prefix = Some(prefix_config(prefix, &settings.serve, &settings.kv));
    }
    config.expert_tier = expert_tier_config(settings)?;
    Ok(config)
}

/// The VRAM expert tier the operator asked for. Unset, it is off for a model with CPU expert kernels and on for one
/// without them (`ExpertTierConfig::for_kernel_set`).
fn expert_tier_config(
    settings: &crate::settings::Settings,
) -> Result<crate::qwen_forward::original_serve_residency::ExpertTierConfig, BackendError> {
    crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_source(settings.env()).map_err(|_| {
        load_failure(LoadPhase::OriginalStack, invalid("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting"))
    })
}

fn prefix_tail_label(tail: Option<crate::qwen_forward::original_serve_stack::TailMode>) -> &'static str {
    use crate::qwen_forward::original_serve_stack::TailMode;
    match tail {
        None => "none",
        Some(TailMode::Off) => "off",
        Some(TailMode::Prompt) => "prompt",
        Some(TailMode::Reply) => "reply",
    }
}

fn expert_tier_label(slots: i32) -> String {
    match slots {
        0 => "off".to_owned(),
        n if n < 0 => "auto".to_owned(),
        n => n.to_string(),
    }
}

/// The effective tuning of a stack configuration as plain values for the start-up report (`serve_meta`); reads nothing
/// else.
pub(super) fn meta_facts(
    config: &StackConfig,
    options: &OriginalServeOptions,
    context_tokens: u32,
) -> crate::serve_meta::ConfigFacts {
    use crate::qwen_forward::original_serve_stack::PrefixBudget;
    let prefix = config.prefix.as_ref().filter(|p| !matches!(p.budget, PrefixBudget::Off));
    crate::serve_meta::ConfigFacts {
        context_tokens,
        chunk: config.capacity,
        prefix_block: prefix.map(|p| p.resolved_block(config.capacity)),
        prefix_tail: prefix_tail_label(prefix.map(|p| p.tail)),
        cpu_workers: config.cpu_workers,
        kv: config.kv_format.name().to_owned(),
        kv_resident_cells: config.kv_resident,
        expert_tier: expert_tier_label(config.expert_tier.effective_slots()),
        expert_per_layer: config.expert_tier.per_layer,
        expert_profile: config.expert_tier.profile.is_some(),
        pcie_frac: config.expert_tier.pcie_frac,
        spec_min_p: options.spec_min_p,
    }
}

/// The operator-facing error for a stack that could not start: the class of the owner's refusal and its
/// fixed text (an unbound producer, an unsealed asset, a budget).
pub(super) fn open_error(failure: &ServeFailure) -> BackendError {
    let message = format!("Original serve stack could not start: {}", failure.describe());
    let code = match failure.error {
        ForwardError::InputAllocation => ErrorCode::ResourceExhausted,
        ForwardError::Unsupported(_) => ErrorCode::UnsupportedModel,
        ForwardError::IdentityMismatch | ForwardError::InvalidDimension => ErrorCode::InvalidRequest,
        _ => ErrorCode::BackendUnavailable,
    };
    BackendError { code, message, retryable: false }
}

/// Hand the prefix cache's summary to the threads that answer status queries (the stack stays on this thread).
pub(super) fn publish_prefix_summary(stack: &OriginalServeStack<'_, '_>, _shared: &Shared) {
    if let Some(summary) = stack.prefix_summary(PREFIX_SUMMARY_HEADS) {
        if let Ok(json) = serde_json::to_string(&summary) {
            if let Ok(mut cell) = PREFIX_SUMMARY.lock() {
                *cell = Some(json);
            }
        }
    }
}

pub(super) fn admission_error(admission: Admission) -> BackendError {
    match admission {
        Admission::Context => exhausted("prompt and output exceed configured context"),
        _ => invalid("unsupported generation request"),
    }
}

/// The tier's share of this request alone: the counters now against those the previous request left.
pub(super) fn tier_shares_since_previous(
    previous: &std::cell::RefCell<Option<leleka_memory::telemetry::TierCounters>>,
    now: leleka_memory::telemetry::TierCounters,
) -> (f64, f64, f64) {
    let mut previous = previous.borrow_mut();
    let shares = leleka_memory::telemetry::tier_shares(previous.as_ref(), &now);
    *previous = Some(now);
    shares
}

/// The prefill and decode times of one request, in milliseconds.
#[derive(Clone, Copy)]
pub(super) struct PhaseDurations {
    pub(super) prefill_ms: f64,
    pub(super) decode_ms: f64,
}

/// The engine's one structured line per finished request (`engine.log`), keyed by the id the API gave the request, so
/// `leleka logs --request ID` can join it with the API's record: tokens, the speculative loop (tokens committed per
/// verified round), the expert tier's share served from VRAM / over PCIe / by the CPU for this request alone.
pub(super) fn log_request_end(
    request_id: &str,
    usage: &Usage,
    timing: PhaseDurations,
    outcome: crate::qwen_forward::original_serve_engine::ServeOutcome,
    shares: Option<(f64, f64, f64)>,
) {
    let PhaseDurations { prefill_ms, decode_ms } = timing;
    let (produced, rounds) = (outcome.produced as u64, outcome.rounds as u64);
    leleka_obs::emit_always(
        leleka_obs::Level::Info,
        "engine",
        "request",
        &leleka_memory::telemetry::request_line_fields(&leleka_memory::telemetry::RequestLine {
            request_id,
            input_tokens: usage.input_tokens,
            reused_tokens: usage.reused_input_tokens,
            output_tokens: usage.output_tokens,
            prefill_ms,
            decode_ms,
            produced,
            rounds,
            shares,
        }),
    );
}

fn capture_opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or_else(|| "null".to_owned(), |v| v.to_string())
}

/// The sampling fields of a capture record.
fn capture_sampling(request: &GenerationRequest) -> String {
    let s = &request.sampling;
    format!(
        "\"top_p_micro\":{},\"top_k\":{},\"min_p_micro\":{},\"repetition_penalty_micro\":{},\
         \"frequency_penalty_micro\":{},\"presence_penalty_micro\":{},\"penalty_last_n\":{},\"seed\":{}",
        capture_opt(s.top_p_micro),
        capture_opt(s.top_k),
        capture_opt(s.min_p_micro),
        capture_opt(s.repetition_penalty_micro),
        capture_opt(s.frequency_penalty_micro),
        capture_opt(s.presence_penalty_micro),
        capture_opt(s.penalty_last_n),
        capture_opt(s.seed)
    )
}

/// The `req-NNNNNN.json` record of one request; `lines` are its prompt and generated id lines.
fn capture_json(
    index: u64,
    request: &GenerationRequest,
    lines: (&str, &str),
    (rounds, reused, prompt_tokens, produced): (u64, u64, usize, usize),
) -> String {
    let (prompt_line, generated_line) = lines;
    let sampling = capture_sampling(request);
    format!(
        "{{\"index\":{index},\"max_new\":{},\"temperature_milli\":{},{sampling},\"prompt_tokens\":{prompt_tokens},\
         \"reused\":{reused},\"rounds\":{rounds},\"produced\":{produced},\"prompt_ids\":[{prompt_line}],\
         \"generated_ids\":[{generated_line}]}}\n",
        request.max_output_tokens, request.temperature_milli
    )
}

/// Token ids as the comma-separated line of the capture file.
fn join_ids<T: std::fmt::Display>(ids: &[T]) -> String {
    ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

/// The prompt ids and the generated ids of one request, as the capture records them.
#[derive(Clone, Copy)]
pub(super) struct CapturedIds<'a> {
    pub(super) prompt: &'a [u32],
    pub(super) generated: &'a [i32],
}

/// `LELEKA_CAPTURE_DIR`: keep the prompt ids and the generated ids of every completed request for offline replay
/// (`original_serve_replay_smoke`). PRIVATE data (the prompt is the user's conversation): never in Git. One
/// `req-NNNNNN.json` per request plus `prompts.ids` / `generated.ids`, one comma-separated line per request.
pub(super) fn capture_request(
    dir: &std::path::Path,
    ids: CapturedIds<'_>,
    request: &GenerationRequest,
    rounds: u64,
    reused: u64,
) {
    use std::io::Write;
    let CapturedIds { prompt, generated } = ids;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let index = NEXT.fetch_add(1, Ordering::Relaxed);
    let prompt_line = join_ids(prompt);
    let generated_line = join_ids(generated);
    let lines = (prompt_line.as_str(), generated_line.as_str());
    let json = capture_json(index, request, lines, (rounds, reused, prompt.len(), generated.len()));
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let _ = std::fs::write(dir.join(format!("req-{index:06}.json")), json);
    for (name, line) in [("prompts.ids", &prompt_line), ("generated.ids", &generated_line)] {
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(name)) {
            let _ = writeln!(file, "{line}");
        }
    }
}
