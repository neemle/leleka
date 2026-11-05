//! The Original verified-window serve path as a backend: explicit mode selection and the owner loop.
//!
//! Selection is pure. `Auto` takes the Original path only when every compiled asset and every verifier
//! window producer it needs is present in this build and the operator configuration can feed it; anything
//! else resolves to the preview path (the Rust-native decoder chain) with the reason logged. `Original`
//! never falls back: it fails closed naming exactly what is missing. `Preview` never starts the Original.
//!
//! The owner loop (Linux x86_64) mirrors the preview loop's command handling and emission rules, but the
//! work of a request is `OriginalServeStack::serve`: the Original's batched prompt read and the
//! `OriginalSpecController` serve loop over the native Verifier with MTP drafting.
use super::BackendError;
use std::path::PathBuf;

/// Which path serves.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OriginalServeMode {
    /// The Original path when it can start, otherwise the preview path.
    Auto,
    /// The Original path or a precise refusal.
    Original,
    /// The Rust-native preview decoder chain.
    Preview,
}
impl OriginalServeMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "original" => Some(Self::Original),
            "preview" => Some(Self::Preview),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Original => "original",
            Self::Preview => "preview",
        }
    }
}

/// Where the routed experts come from for the Original path. The window CPU tier and the prompt arena read the
/// bank of the selected binding, so exactly one form must be admitted before the stack opens.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExpertSource {
    /// A RAM copy of the routed experts of shard 0 (about 50 GB, page-locked): the server form, as the serve smoke does.
    #[cfg_attr(not(target_os = "windows"), default)]
    Resident,
    /// Read-only shared mappings of shard 0, nothing copied: the low-RAM (laptop) form, `docs/laptop-profile.md`.
    /// The only form on Windows (the 50 GB resident copy is not offered there).
    #[cfg_attr(target_os = "windows", default)]
    Mapped,
}
impl ExpertSource {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "resident" if cfg!(not(target_os = "windows")) => Some(Self::Resident),
            "mapped" => Some(Self::Mapped),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Mapped => "mapped",
        }
    }
}

/// The prefix cache's pool summary (JSON), published by the owner thread after every request and read by whichever thread answers
/// a status query. One backend per process, so one cell.
static PREFIX_SUMMARY: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// The last published pool summary of the prefix cache, if the cache is on.
pub(super) fn published_prefix_summary() -> Option<String> {
    PREFIX_SUMMARY.lock().ok().and_then(|cell| cell.clone())
}

/// `--prefix-cache-tail`: checkpoints at the end of a request, where the agent's next turn resumes (`docs/prefix-cache.md`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PrefixTail {
    /// Grid checkpoints only: a hit equals a full read on the chunk grid (the default).
    #[default]
    Off,
    /// Also one at the end of the prompt's prefill (an extra chunk boundary, a prefill state).
    Prompt,
    /// Also one at the end of the decode (the model's own decode state, like the Original's live continuation; EXPERIMENTAL).
    Reply,
}
impl PrefixTail {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "off" => Some(Self::Off),
            "prompt" => Some(Self::Prompt),
            "reply" => Some(Self::Reply),
            _ => None,
        }
    }
}

/// `--prefix-cache-mib` / `--prefix-cache-block`: the cross-session prefix cache (`docs/prefix-cache.md`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PrefixCacheOptions {
    /// Checkpoints at the end of a request (`--prefix-cache-tail`).
    pub tail: PrefixTail,
    /// Host-RAM budget in bytes: `None` = auto from the memory available when the stack opens, `Some(0)` = off.
    pub budget_bytes: Option<u64>,
    /// Tokens per block and per chunk-grid step (a multiple of 256, at most the prefill capacity); 0 = the prefill capacity.
    pub block_tokens: usize,
    /// Seconds an unused cached session is kept (`None` = the policy default, 60 minutes; 0 = no time limit).
    pub retention_s: Option<u64>,
}

/// Operator choices of the Original path. Nothing here enters an RPC.
#[derive(Clone, Debug)]
pub struct OriginalServeOptions {
    pub mode: OriginalServeMode,
    /// Prompt chunk capacity of the batched prefill (an admitted Original capacity, at most 8192);
    /// `None` takes the stack default.
    pub prefill_capacity: Option<usize>,
    /// `--mtp DIR`: the Original-literal MTP directory; `None` takes the digest-pinned pack of the binding.
    pub mtp_rt_directory: Option<PathBuf>,
    /// `--spec-min-p`: the draft-probability floor of a window (0 keeps the full window).
    pub spec_min_p: f32,
    /// `--kv`: QSA K/V storage; `None` takes INT8, the only format with sealed owners.
    pub kv_format: Option<crate::memory_plan::KvFormat>,
    /// `--kv-resident N`: cells per QSA layer kept in VRAM (0 = the whole context); `None` takes 32768.
    pub kv_resident: Option<usize>,
    /// `--prompt-cache N`: conversation checkpoints kept between requests (default 6, as in the Original);
    /// 0 reads every request from the empty prompt.
    pub prompt_cache: usize,
    /// `--prompt-cache-every N`: also a checkpoint every N freshly read prompt tokens (0 = turn boundaries only).
    pub prompt_cache_every: usize,
    /// `--prompt-cache-root N`: checkpoint the first turn boundary of a prompt read from 0 when at least N in.
    pub prompt_cache_root: usize,
    /// `--turn-token ID`: the token that opens a chat turn (`<|im_start|>`); `None` = no turn checkpoints.
    pub turn_token: Option<u32>,
    /// `--expert-source resident|mapped`: how the routed-expert bank is admitted before the stack opens.
    pub expert_source: ExpertSource,
    /// `--prefix-cache-mib`: the cross-session prefix cache. `None` leaves the conversation cache above in charge;
    /// `Some` replaces it (the prompt is then read on a token grid, `docs/prefix-cache.md`).
    pub prefix_cache: Option<PrefixCacheOptions>,
    /// CPU expert workers (1..=64); `None` takes `LELEKA_ORIGINAL_SERVE_CPU_WORKERS` or the stack default.
    pub cpu_workers: Option<i32>,
}
impl Default for OriginalServeOptions {
    fn default() -> Self {
        Self {
            mode: OriginalServeMode::Auto,
            prefill_capacity: None,
            mtp_rt_directory: None,
            spec_min_p: 0.0,
            kv_format: None,
            kv_resident: None,
            prompt_cache: 6,
            prompt_cache_every: 16_384,
            prompt_cache_root: 2048,
            turn_token: Some(crate::qwen_forward::original_serve_stack::TURN_TOKEN),
            expert_source: ExpertSource::default(),
            prefix_cache: None,
            cpu_workers: None,
        }
    }
}
impl OriginalServeOptions {
    /// `validate` for the run-time tuning (`serve_tuning.rs`), which reports a plain message.
    pub fn validate_for_tuning(&self) -> Result<(), String> {
        let workers_ok = self.cpu_workers.is_none_or(|w| (1..=15).contains(&w));
        if !workers_ok {
            return Err("cpu_workers must be 1..=15".into());
        }
        self.validate().map_err(|error| error.message)
    }
    pub(super) fn validate(&self) -> Result<(), BackendError> {
        let capacity_ok = self.prefill_capacity.is_none_or(|c| [256, 512, 1024, 2048, 3072, 4096, 6144, 8192].contains(&c));
        let directory_ok = self.mtp_rt_directory.as_ref().is_none_or(|d| !d.as_os_str().is_empty());
        let cache_ok = self.prompt_cache <= 64 && self.turn_token.is_none_or(|t| t < 248_320);
        let prefix_ok = self.prefix_cache.as_ref().is_none_or(|p| p.block_tokens % 256 == 0 && p.block_tokens <= 8192);
        if !capacity_ok || !directory_ok || !cache_ok || !prefix_ok || !self.spec_min_p.is_finite() || !(0.0..=1.0).contains(&self.spec_min_p) {
            return Err(super::invalid("invalid Original serve options"));
        }
        Ok(())
    }
    /// The stack's conversation-cache configuration, `None` when `--prompt-cache 0`.
    pub(super) fn conversation(&self) -> Option<crate::qwen_forward::original_serve_stack::ConversationConfig> {
        (self.prompt_cache > 0).then(|| crate::qwen_forward::original_serve_stack::ConversationConfig {
            prompt_cache: self.prompt_cache,
            prompt_cache_every: self.prompt_cache_every,
            prompt_cache_root: self.prompt_cache_root,
            turn_token: self.turn_token,
            ..crate::qwen_forward::original_serve_stack::ConversationConfig::original()
        })
    }
}

/// The resolved path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OriginalServeChoice {
    Original,
    Preview { reason: String },
}

/// The facts of the operator configuration that decide eligibility.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ConfigFacts {
    pub(super) kar_inherited: bool,
    pub(super) kar_staged: bool,
    pub(super) mtp: bool,
    pub(super) kar_expert: bool,
    /// EXPERIMENTAL (`LELEKA_ORIGINAL_SERVE_GGUF_PLE=1`, profile `rtx5090-32g-gguf-ple`): the Original path may run without any KAR archive, the PLE rows
    /// coming from the GGUF shard (`qwen4exp-native-mtp-v1`). Off by default; a KAR load without an archive is still refused at Load.
    pub(super) gguf_ple: bool,
    /// Any experimental mode (`NativeBackendConfig::experimental`) is enabled.
    pub(super) experimental: bool,
    pub(super) context_tokens: u32,
}

/// Why the configuration cannot feed the Original path, if it cannot.
fn ineligible(facts: &ConfigFacts) -> Option<&'static str> {
    if facts.kar_expert {
        return Some(
            "a KAR expert source is configured: the Original executors read the pinned model's own mapped routed experts, not a KAR level decode",
        );
    }
    if facts.experimental {
        return Some("an experimental mode is configured and the Original path does not consume it");
    }
    if facts.kar_staged || (!facts.kar_inherited && !facts.gguf_ple) {
        return Some("the Original path needs the inherited sealed KAR archive (no staged KAR source)");
    }
    if !facts.mtp {
        return Some("the Original path needs the MTP pack");
    }
    if facts.context_tokens == 0 || u64::from(facts.context_tokens) > leleka_context::rope_scaling::TRAINED_CONTEXT {
        return Some("the Original MTP drafter bank is frozen at the trained context");
    }
    None
}

/// Pure path selection. `unsealed` names what the build still lacks (`unsealed_original_serve_assets`).
pub(super) fn choose(
    mode: OriginalServeMode,
    facts: &ConfigFacts,
    unsealed: &[&str],
) -> Result<OriginalServeChoice, BackendError> {
    match mode {
        OriginalServeMode::Preview => Ok(OriginalServeChoice::Preview { reason: "preview selected".to_owned() }),
        OriginalServeMode::Auto => {
            if let Some(why) = ineligible(facts) {
                return Ok(OriginalServeChoice::Preview { reason: why.to_owned() });
            }
            if !unsealed.is_empty() {
                return Ok(OriginalServeChoice::Preview {
                    reason: format!("the build lacks: {}", unsealed.join(", ")),
                });
            }
            Ok(OriginalServeChoice::Original)
        }
        OriginalServeMode::Original => {
            if let Some(why) = ineligible(facts) {
                return Err(super::invalid_dynamic(format!("Original serve cannot start: {why}")));
            }
            if !unsealed.is_empty() {
                return Err(super::unsupported_dynamic(format!(
                    "Original serve is selected but this build lacks: {}",
                    unsealed.join(", ")
                )));
            }
            Ok(OriginalServeChoice::Original)
        }
    }
}

/// Request-size admission shared with the stack: `n + max_new + 8 <= max_context`.
pub(super) fn context_fits(prompt_tokens: usize, max_new: usize, max_context: u32) -> bool {
    prompt_tokens
        .checked_add(max_new)
        .and_then(|n| n.checked_add(8))
        .is_some_and(|needed| needed <= max_context as usize)
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn current_unsealed() -> Vec<&'static str> {
    leleka_cuda_driver::unsealed_original_serve_assets()
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) fn current_unsealed() -> Vec<&'static str> {
    vec!["linux x86_64 CUDA platform"]
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) use runner::{run, Run};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod runner {
    use super::super::{
        emit_terminal, exhausted, invalid, load_failure, prepare_prompt, request_sampler, clock_seed, unavailable,
        ActiveGuard, BackendError, Command, ContractError, ErrorCode, FinishReason, GenerationEvent,
        GenerationFailure, GenerationSink, GenerationTerminal, LoadPhase, LoadedModel, ModelBinding, Reply, Shared,
        Tokenizer, Usage, Utf8Pending, BACKPRESSURE_TIMEOUT, GENERATION_TIMEOUT, QUEUE,
    };
    use super::{context_fits, OriginalServeOptions, PrefixTail, PREFIX_SUMMARY};

    type GpuProbe = Box<dyn Fn() -> Option<leleka_memory::telemetry::GpuSample> + Send + Sync>;

    /// The telemetry sampler's view of the GPU: NVML when `libnvidia-ml` loads, otherwise polling `nvidia-smi` (WSL2, containers
    /// without the management library), otherwise nothing (the document then has no `gpu` block).
    fn gpu_probe(ordinal: u32) -> Option<GpuProbe> {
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
                })
            })),
            None => leleka_memory::smi::probe(ordinal),
        }
    }
    use crate::qwen_forward::{
        contract::Error as ForwardError,
        original_serve_engine::ServeStop,
        original_serve_request::{Admission, ServeError, ServeRequest},
        original_serve_stack::{OriginalServeStack, StackConfig},
        original_serve_verifier::ServeFailure,
    };
    use leleka_backend_api::GenerationRequest;
    use std::{
        path::PathBuf,
        rc::Rc,
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc::{self, Receiver},
        },
        thread,
        time::{Duration, Instant},
    };

    /// Everything the Original owner loop needs from `serve_load` once the context exists.
    pub(in super::super) struct Run<'a, 'd> {
        pub(in super::super) context_tokens: u32,
        pub(in super::super) rx: &'a Receiver<Command>,
        pub(in super::super) shared: &'a Shared,
        pub(in super::super) binding: ModelBinding,
        pub(in super::super) context: Rc<leleka_cuda_driver::Context<'d>>,
        pub(in super::super) tokenizer: Tokenizer,
        pub(in super::super) eos: u32,
        pub(in super::super) loaded: LoadedModel,
        pub(in super::super) reply: &'a Reply<LoadedModel>,
        pub(in super::super) options: &'a OriginalServeOptions,
        /// The model files, for the start-up report only (size and mtime are read; the content never is).
        pub(in super::super) model_files: Vec<PathBuf>,
    }

    /// Host memory a reconfigure needs beside the soft floor: the reopened stack's pinned K/V (3.1 GiB at 262,144 cells), rings and pools.
    const RECONFIGURE_HEADROOM_BYTES: u64 = 4 << 30;

    /// The serve stack's configuration for these settings (everything except the weights, which stay loaded).
    fn stack_config(options: &OriginalServeOptions, context_tokens: u32) -> Result<StackConfig, BackendError> {
        let mut config = StackConfig::new(i64::from(context_tokens));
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
        config.conversation = options.conversation();
        if let Some(prefix) = options.prefix_cache.as_ref() {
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
                ..PrefixConfig::auto()
            };
            if let Some(seconds) = prefix.retention_s {
                prefix_config.policy.retention_ms = seconds.saturating_mul(1000);
            }
            config.prefix = Some(prefix_config);
        }
        // The VRAM expert tier (off unless LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS / _EXPERT_PROFILE select it).
        config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
            .map_err(|_| load_failure(LoadPhase::OriginalStack, invalid("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting")))?;
        Ok(config)
    }

    /// The effective tuning of a stack configuration as plain values for the start-up report (`serve_meta`); reads nothing else.
    fn meta_facts(config: &StackConfig, options: &OriginalServeOptions, context_tokens: u32) -> crate::serve_meta::ConfigFacts {
        use crate::qwen_forward::original_serve_stack::{PrefixBudget, TailMode};
        let prefix = config.prefix.as_ref().filter(|p| !matches!(p.budget, PrefixBudget::Off));
        let slots = config.expert_tier.effective_slots();
        crate::serve_meta::ConfigFacts {
            context_tokens,
            chunk: config.capacity,
            prefix_block: prefix.map(|p| p.resolved_block(config.capacity)),
            prefix_tail: match prefix.map(|p| p.tail) {
                None => "none",
                Some(TailMode::Off) => "off",
                Some(TailMode::Prompt) => "prompt",
                Some(TailMode::Reply) => "reply",
            },
            cpu_workers: config.cpu_workers,
            kv: config.kv_format.name().to_owned(),
            kv_resident_cells: config.kv_resident,
            expert_tier: match slots {
                0 => "off".to_owned(),
                n if n < 0 => "auto".to_owned(),
                n => n.to_string(),
            },
            expert_per_layer: config.expert_tier.per_layer,
            expert_profile: config.expert_tier.profile.is_some(),
            pcie_frac: config.expert_tier.pcie_frac,
            spec_min_p: options.spec_min_p,
        }
    }

    /// The operator-facing error for a stack that could not start: the class of the owner's refusal and its
    /// fixed text (an unbound producer, an unsealed asset, a budget).
    fn open_error(failure: &ServeFailure) -> BackendError {
        let message = format!("Original serve stack could not start: {}", failure.describe());
        let code = match failure.error {
            ForwardError::InputAllocation => ErrorCode::ResourceExhausted,
            ForwardError::Unsupported(_) => ErrorCode::UnsupportedModel,
            ForwardError::IdentityMismatch | ForwardError::InvalidDimension => ErrorCode::InvalidRequest,
            _ => ErrorCode::BackendUnavailable,
        };
        BackendError { code, message, retryable: false }
    }

    /// Number of checkpoint heads a pool summary carries.
    const PREFIX_SUMMARY_HEADS: usize = 512;

    /// Hand the prefix cache's summary to the threads that answer status queries (the stack stays on this thread).
    fn publish_prefix_summary(stack: &OriginalServeStack<'_, '_>, _shared: &Shared) {
        if let Some(summary) = stack.prefix_summary(PREFIX_SUMMARY_HEADS) {
            if let Ok(json) = serde_json::to_string(&summary) {
                if let Ok(mut cell) = PREFIX_SUMMARY.lock() {
                    *cell = Some(json);
                }
            }
        }
    }

    fn emit_event(
        sink: &GenerationSink,
        cancelled: &dyn Fn() -> bool,
        event: GenerationEvent,
    ) -> Result<(), GenerationFailure> {
        let start = Instant::now();
        loop {
            if cancelled() {
                return Err(GenerationFailure::Cancelled);
            }
            match sink.try_emit(event.clone()) {
                Ok(()) => return Ok(()),
                Err(ContractError::GenerationBackpressure) if start.elapsed() < BACKPRESSURE_TIMEOUT => {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(ContractError::GenerationClosed) => return Err(GenerationFailure::Cancelled),
                _ => return Err(exhausted("generation output backpressure deadline exceeded").into()),
            }
        }
    }

    fn admission_error(admission: Admission) -> BackendError {
        match admission {
            Admission::Context => exhausted("prompt and output exceed configured context"),
            _ => invalid("unsupported generation request"),
        }
    }

    /// The expert tier's counters after the previous request, to turn the stack-lifetime figures into a request's share.
    static PREVIOUS_TIER: std::sync::Mutex<Option<leleka_memory::telemetry::TierCounters>> = std::sync::Mutex::new(None);

    /// The engine's one structured line per finished request (`engine.log`), keyed by the id the API gave the request, so
    /// `leleka logs --request ID` can join it with the API's record: tokens, the speculative loop (tokens committed per
    /// verified round), the expert tier's share served from VRAM / over PCIe / by the CPU for this request alone.
    fn log_request_end(
        request_id: &str,
        usage: &Usage,
        prefill_ms: f64,
        decode_ms: f64,
        produced: u64,
        rounds: u64,
        tier: Option<leleka_memory::telemetry::TierCounters>,
    ) {
        let shares = tier.map(|now| {
            let mut previous = PREVIOUS_TIER.lock().unwrap_or_else(|p| p.into_inner());
            let shares = leleka_memory::telemetry::tier_shares(previous.as_ref(), &now);
            *previous = Some(now);
            shares
        });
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

    /// `LELEKA_CAPTURE_DIR`: keep the prompt ids and the generated ids of every completed request for offline replay
    /// (`original_serve_replay_smoke`). PRIVATE data (the prompt is the user's conversation): never in Git. One
    /// `req-NNNNNN.json` per request plus `prompts.ids` / `generated.ids`, one comma-separated line per request.
    fn capture_request(dir: &std::path::Path, prompt: &[u32], generated: &[i32], request: &GenerationRequest, rounds: u64, reused: u64) {
        use std::io::Write;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let index = NEXT.fetch_add(1, Ordering::Relaxed);
        let join = |ids: &mut dyn Iterator<Item = i64>| ids.map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        let prompt_line = join(&mut prompt.iter().map(|&t| i64::from(t)));
        let generated_line = join(&mut generated.iter().map(|&t| i64::from(t)));
        let s = &request.sampling;
        fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
            v.map_or_else(|| "null".to_owned(), |v| v.to_string())
        }
        let json = format!(
            "{{\"index\":{index},\"max_new\":{},\"temperature_milli\":{},\"top_p_micro\":{},\"top_k\":{},\"min_p_micro\":{},\"repetition_penalty_micro\":{},\"frequency_penalty_micro\":{},\"presence_penalty_micro\":{},\"penalty_last_n\":{},\"seed\":{},\"prompt_tokens\":{},\"reused\":{reused},\"rounds\":{rounds},\"produced\":{},\"prompt_ids\":[{prompt_line}],\"generated_ids\":[{generated_line}]}}
",
            request.max_output_tokens, request.temperature_milli, opt(s.top_p_micro), opt(s.top_k), opt(s.min_p_micro), opt(s.repetition_penalty_micro),
            opt(s.frequency_penalty_micro), opt(s.presence_penalty_micro), opt(s.penalty_last_n), opt(s.seed), prompt.len(), generated.len()
        );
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

    #[cfg(test)]
    mod capture_tests {
        use super::*;

        #[test]
        fn a_captured_request_is_json_with_the_ids_and_one_line_per_request_in_the_id_files() {
            let dir = std::env::temp_dir().join(format!("leleka-capture-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let request = GenerationRequest {
                request_id: "r".into(),
                prompt: String::new(),
                max_output_tokens: 64,
                temperature_milli: 0,
                sampling: Default::default(),
            };
            capture_request(&dir, &[1, 2, 3], &[7, 8], &request, 2, 1);
            capture_request(&dir, &[1, 2, 3, 7, 8, 9], &[5], &request, 1, 4);
            let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
            let first = names.iter().filter(|n| n.starts_with("req-")).min().cloned().unwrap();
            let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join(&first)).unwrap()).unwrap();
            assert_eq!(doc["prompt_ids"], serde_json::json!([1, 2, 3]));
            assert_eq!(doc["generated_ids"], serde_json::json!([7, 8]));
            assert_eq!(doc["max_new"], 64);
            assert!(doc["top_k"].is_null());
            let prompts = std::fs::read_to_string(dir.join("prompts.ids")).unwrap();
            assert_eq!(prompts.lines().count(), 2);
            assert!(prompts.lines().any(|l| l == "1,2,3,7,8,9"));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// One request over the stack; the caller owns the stream/terminal bookkeeping.
    #[allow(clippy::too_many_arguments)]
    fn generate(
        stack: &mut OriginalServeStack<'_, '_>,
        tokenizer: &Tokenizer,
        sink: &GenerationSink,
        cancel: &AtomicBool,
        shared: &Shared,
        eos: u32,
        prompt: &[u32],
        request: &GenerationRequest,
        spec_min_p: f32,
    ) -> Result<(FinishReason, Usage), GenerationFailure> {
        let sampler = request_sampler(request, clock_seed()).map_err(|_| invalid("unsupported generation request"))?;
        let serve_request = ServeRequest::new(
            prompt.iter().map(|&t| t as i32).collect(),
            request.max_output_tokens as usize,
            sampler.as_ref(),
            clock_seed(),
            spec_min_p,
            crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
        );
        let stop_tokens = crate::qwen_forward::original_serve_request::original_stop_tokens(eos);
        let cancelled = || cancel.load(Ordering::Acquire) || shared.shutdown.load(Ordering::Acquire) || sink.is_closed();
        let start = Instant::now();
        let mut utf8 = Utf8Pending::default();
        let mut count: u64 = 0;
        let mut captured: Option<GenerationFailure> = None;
        let mut timed_out = false;
        let mut generated_ids: Vec<i32> = Vec::new();
        leleka_memory::telemetry::request_started(prompt.len() as u64);
        let result = {
            let mut emit = |tokens: &[i32]| -> Result<(), ForwardError> {
                generated_ids.extend_from_slice(tokens);
                leleka_memory::telemetry::tokens_delivered(tokens.len() as u64);
                let mut deliver = |token: i32| -> Result<(), GenerationFailure> {
                    count += 1;
                    if stop_tokens.contains(&token) {
                        // the authoritative EOS (<|im_end|> or <|endoftext|>) counts as an output token and carries no text
                        return Ok(());
                    }
                    let bytes = tokenizer
                        .decode_bytes(&[token as u32])
                        .map_err(|_| unavailable("native token decoding failed"))?;
                    if let Some(text) = utf8.push(&bytes)? {
                        emit_event(sink, &cancelled, GenerationEvent::TextDelta { text })?;
                    }
                    Ok(())
                };
                for &token in tokens {
                    if let Err(failure) = deliver(token) {
                        captured = Some(failure);
                        return Err(ForwardError::InputRead);
                    }
                }
                Ok(())
            };
            let mut cancel_probe = || {
                if start.elapsed() > GENERATION_TIMEOUT {
                    timed_out = true;
                    return true;
                }
                cancelled()
            };
            stack.serve(&serve_request, &mut emit, &mut cancel_probe)
        };
        if let Some(failure) = captured.take() {
            leleka_memory::telemetry::request_aborted();
            return Err(failure);
        }
        if timed_out {
            leleka_memory::telemetry::request_aborted();
            return Err(unavailable("generation deadline exceeded").into());
        }
        let outcome = match result {
            Ok(outcome) => outcome,
            Err(ServeError::Cancelled) => {
                leleka_memory::telemetry::request_aborted();
                return Err(GenerationFailure::Cancelled);
            }
            Err(ServeError::Refused(admission)) => {
                leleka_memory::telemetry::request_aborted();
                return Err(admission_error(admission).into());
            }
            Err(ServeError::Failed(error)) => {
                leleka_memory::telemetry::request_aborted();
                use std::io::Write;
                let _ = writeln!(std::io::stderr().lock(), "leleka-serve request failed: class={error:?}");
                return Err(unavailable("Original serve request failed").into());
            }
            Err(ServeError::Broken(error)) => {
                leleka_memory::telemetry::request_aborted();
                use std::io::Write;
                let _ = writeln!(std::io::stderr().lock(), "leleka-serve stack lost an owner: class={error:?}");
                return Err(unavailable("Original serve stack lost a physical owner").into());
            }
        };
        if let Some(directory) = crate::settings::process().serve.capture_dir.as_ref() {
            capture_request(std::path::Path::new(directory), prompt, &generated_ids, request, outcome.rounds as u64, stack.reused_tokens() as u64);
        }
        let reason = match outcome.stop {
            ServeStop::Eos => FinishReason::Stop,
            ServeStop::Length | ServeStop::Context => FinishReason::Length,
        };
        if matches!(reason, FinishReason::Length) {
            utf8.finish_length(|text| emit_event(sink, &cancelled, GenerationEvent::TextDelta { text }))?;
        } else {
            utf8.finish()?;
        }
        let usage = Usage {
            input_tokens: prompt.len() as u64,
            output_tokens: count,
            reused_input_tokens: stack.reused_tokens() as u64,
        };
        let (prompt_ms, decode_ms) = stack.last_timing();
        leleka_memory::telemetry::request_finished(usage.input_tokens, usage.reused_input_tokens, usage.output_tokens, prompt_ms, decode_ms);
        let tier_stats = stack.expert_tier_stats();
        let tier = tier_stats.map(|s| leleka_memory::telemetry::TierCounters {
            groups: s.groups,
            vram_entries: s.vram_entries,
            pcie_entries: s.pcie_entries,
            cpu_entries: s.cpu_entries,
            adaptations: s.adaptations,
            swaps: s.swaps,
        });
        leleka_memory::telemetry::request_detail(&request.request_id, outcome.rounds as u64, tier);
        emit_event(sink, &cancelled, GenerationEvent::Usage(usage.clone()))?;
        log_request_end(&request.request_id, &usage, prompt_ms, decode_ms, outcome.produced as u64, outcome.rounds as u64, tier);
        if leleka_obs::settings().legacy {
            // the exact lines scripts/e2e/analyze_session.py parses
            leleka_obs::legacy_line(&format!(
                "leleka-serve request outcome=completed produced={} rounds={} reused={}",
                outcome.produced,
                outcome.rounds,
                stack.reused_tokens()
            ));
            if let Some(stats) = tier_stats {
                leleka_obs::legacy_line(&format!("leleka-serve {}", stats.describe()));
            }
        }
        if cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok((reason, usage))
    }

    /// Open the stack, answer the load, then serve commands until unload/shutdown. Returns the unload reply
    /// target, as `serve_load` does after its loop.
    pub(in super::super) fn run(args: Run<'_, '_>) -> Result<(), BackendError> {
        let Run { context_tokens, rx, shared, binding, context, tokenizer, eos, loaded, reply, options, model_files } = args;
        // the settings can change at run time (`Command::Reconfigure`): this thread owns the current copy
        let mut options = options.clone();
        let mut context_tokens = context_tokens;
        options.validate()?;
        let config = stack_config(&options, context_tokens)?;
        let mut workers = config.cpu_workers;
        // STRA-325: build id, recorded model digest and effective tuning, once, before the stack opens (operator log only; reads nothing the stack uses)
        crate::serve_meta::emit(&crate::serve_meta::startup_lines(
            &crate::serve_meta::BuildInfo::current(),
            &crate::serve_meta::ProfileInfo::from_settings(crate::settings::process()),
            &crate::serve_meta::ModelInfo::recorded(&loaded.descriptor.artifact_digest, &model_files),
            &meta_facts(&config, &options, context_tokens),
        ));
        let stack = OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config).map_err(|failure| {
            use std::io::Write;
            let _ = writeln!(std::io::stderr().lock(), "leleka-serve open: {}", failure.describe());
            load_failure(LoadPhase::OriginalStack, open_error(&failure))
        })?;
        crate::serve_meta::emit(&[crate::serve_meta::cache_line(&match stack.prefix_summary(0) {
            Some(summary) => crate::serve_meta::CacheFacts {
                prefix_on: true,
                prefix_entries: summary.nodes,
                prefix_blocks: summary.blocks,
                prefix_used_bytes: summary.used_bytes,
                prefix_budget_bytes: summary.budget_bytes,
            },
            None => crate::serve_meta::CacheFacts { prefix_on: false, prefix_entries: 0, prefix_blocks: 0, prefix_used_bytes: 0, prefix_budget_bytes: 0 },
        })]);
        publish_prefix_summary(&stack, shared);
        crate::load_clock::lap("serve_stack_open_total");
        // The first release (right after the expert bank was copied) cannot see what the stack open reads next: the dense tensors of shard 0 and the
        // MTP pack go through the page cache (4-5 GiB measured at idle on the 5090), and the resident copies are in the engine's own memory. Give
        // those pages back too, so that no model byte is held twice (clean pages only, POSIX_FADV_DONTNEED, never drop_caches; best effort).
        #[cfg(target_os = "linux")]
        if options.expert_source == crate::backend::ExpertSource::Resident {
            let mut files: Vec<PathBuf> = model_files.clone();
            if let Some(dir) = options.mtp_rt_directory.as_ref() {
                files.extend(["experts.bin", "dense.bin"].map(|name| dir.join(name)));
            }
            let paths: Vec<&std::path::Path> = files.iter().map(PathBuf::as_path).collect();
            crate::memory_governor::drop_file_cache(&paths);
        }
        leleka_memory::telemetry::set_settings(crate::serve_tuning::describe(&options, context_tokens, workers, None));
        // operator telemetry: GPU/RAM/CPU once a second, throughput and cache hits recorded per request
        leleka_memory::telemetry::set_context_max(u64::from(context_tokens));
        let _telemetry = leleka_memory::telemetry::start(gpu_probe(crate::backend::GPU_ORDINAL.load(Ordering::Relaxed)), Duration::from_secs(1));
        let mut stack = Some(stack);
        if shared.shutdown.load(Ordering::Acquire) {
            if let Some(stack) = stack.take() {
                let _ = stack.close();
            }
            return Err(load_failure(LoadPhase::Cancellation, unavailable("native load cancelled")));
        }
        shared.ready.store(true, Ordering::Release);
        crate::load_clock::lap("ready_published");
        if reply.send(Ok(loaded.clone())).is_err() {
            shared.ready.store(false, Ordering::Release);
            if let Some(stack) = stack.take() {
                let _ = stack.close();
            }
            drop(stack);
            let _ = Rc::try_unwrap(context).map(|c| c.close());
            return Ok(());
        }
        let mut unload_reply = None;
        let mut last_sweep = Instant::now();
        while !shared.shutdown.load(Ordering::Acquire) {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // sessions idle past the retention time give their host memory back
                    if last_sweep.elapsed() >= Duration::from_secs(15) {
                        last_sweep = Instant::now();
                        if let Some(owner) = stack.as_mut() {
                            let expired = owner.prefix_expire_idle();
                            if expired > 0 {
                                use std::io::Write;
                                let _ = writeln!(std::io::stderr().lock(), "leleka-serve prefix retention: expired {expired} idle checkpoint(s); {}", owner.prefix_metrics().unwrap_or_default());
                                publish_prefix_summary(owner, shared);
                            }
                        }
                    }
                    continue;
                }
                Err(_) => break,
                Ok(Command::Load(_, _, reply)) => {
                    let _ = reply.send(Err(exhausted("unload the existing model before another load")));
                }
                Ok(Command::Reconfigure(text, reply)) => {
                    let outcome = (|| -> Result<String, BackendError> {
                        let tuning = crate::serve_tuning::Tuning::parse(&text).map_err(super::super::invalid_dynamic)?;
                        let mut next_options = options.clone();
                        let mut next_context = context_tokens;
                        let changed = tuning.apply(&mut next_options, &mut next_context).map_err(super::super::invalid_dynamic)?;
                        if changed.is_empty() || stack.is_none() {
                            return Ok(crate::serve_tuning::describe(&options, context_tokens, workers, None).to_string());
                        }
                        use std::io::Write;
                        // The old stack is closed before the new one opens, so the new one's pinned host memory (K/V, rings, pools) must fit in
                        // what is free now. Refuse up front on a starved host instead of leaving the engine without a stack (live native run 2026-10-25).
                        if let Some(governor) = leleka_memory::Governor::global() {
                            let need = governor.policy().soft_floor.saturating_add(RECONFIGURE_HEADROOM_BYTES);
                            if let Some(available) = governor.probe().effective_available().filter(|available| *available < need) {
                                return Err(BackendError {
                                    code: ErrorCode::ResourceExhausted,
                                    message: format!(
                                        "reconfigure refused: only {} MiB of host memory are available and reopening the serve stack needs {} MiB (the soft floor plus {} MiB); free memory first or restart with `leleka up`; nothing was changed",
                                        available >> 20,
                                        need >> 20,
                                        RECONFIGURE_HEADROOM_BYTES >> 20
                                    ),
                                    retryable: false,
                                });
                            }
                        }
                        let _ = writeln!(std::io::stderr().lock(), "leleka-serve reconfigure: {changed:?}; reopening the serve stack");
                        let started = Instant::now();
                        shared.ready.store(false, Ordering::Release);
                        if let Some(old) = stack.take() {
                            if old.close().is_err() {
                                shared.shutdown.store(true, Ordering::Release);
                                return Err(unavailable("Original serve stack cleanup failed during reconfigure"));
                            }
                        }
                        let open = |options: &OriginalServeOptions, tokens: u32| -> Result<(OriginalServeStack<'_, '_>, i32), BackendError> {
                            let config = stack_config(options, tokens)?;
                            let workers = config.cpu_workers;
                            let opened = OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config).map_err(|failure| open_error(&failure))?;
                            Ok((opened, workers))
                        };
                        match open(&next_options, next_context) {
                            Ok((opened, w)) => {
                                publish_prefix_summary(&opened, shared);
                                stack = Some(opened);
                                options = next_options;
                                context_tokens = next_context;
                                workers = w;
                            }
                            Err(failure) => {
                                let _ = writeln!(std::io::stderr().lock(), "leleka-serve reconfigure failed: {}; reopening with the previous settings", failure.message);
                                match open(&options, context_tokens) {
                                    Ok((again, w)) => {
                                        publish_prefix_summary(&again, shared);
                                        stack = Some(again);
                                        workers = w;
                                        shared.ready.store(true, Ordering::Release);
                                    }
                                    Err(_) => {
                                        shared.shutdown.store(true, Ordering::Release);
                                        // No stack is left and none can be built here: end the process a moment after the reply goes out so that the
                                        // supervisor starts a fresh engine instead of keeping a half-dead one.
                                        let _ = writeln!(std::io::stderr().lock(), "leleka-serve: reconfigure and rollback both failed; exiting so that the supervisor restarts the engine");
                                        thread::spawn(|| {
                                            thread::sleep(Duration::from_secs(2));
                                            std::process::exit(70);
                                        });
                                        return Err(unavailable("reconfigure failed and the previous settings could not be restored"));
                                    }
                                }
                                return Err(BackendError {
                                    code: ErrorCode::InvalidRequest,
                                    message: format!("reconfigure refused: {}; the previous settings are back", failure.message),
                                    retryable: false,
                                });
                            }
                        }
                        shared.ready.store(true, Ordering::Release);
                        leleka_memory::telemetry::set_context_max(u64::from(context_tokens));
                        let effective = crate::serve_tuning::describe(&options, context_tokens, workers, None);
                        leleka_memory::telemetry::set_settings(effective.clone());
                        let _ = writeln!(std::io::stderr().lock(), "leleka-serve reconfigure done in {:.1} s", started.elapsed().as_secs_f64());
                        Ok(effective.to_string())
                    })();
                    let _ = reply.send(outcome);
                }
                Ok(Command::Unload(candidate, reply)) => {
                    if candidate != loaded {
                        let _ = reply.send(Err(invalid("unknown loaded model handle")));
                    } else {
                        unload_reply = Some(reply);
                        break;
                    }
                }
                Ok(Command::Generate(candidate, request, cancel, reply)) => {
                    let _guard = ActiveGuard(shared);
                    if candidate != loaded {
                        let _ = reply.send(Err(invalid("unknown loaded model handle")));
                        continue;
                    }
                    if !shared.ready.load(Ordering::Acquire) {
                        let _ = reply.send(Err(unavailable("native model is not ready")));
                        continue;
                    }
                    let prompt = match prepare_prompt(&tokenizer, &request, context_tokens) {
                        Ok(prompt) => prompt,
                        Err(error) => {
                            let _ = reply.send(Err(error));
                            continue;
                        }
                    };
                    if !context_fits(prompt.len(), request.max_output_tokens as usize, context_tokens) {
                        let _ = reply.send(Err(exhausted("prompt and output exceed configured context")));
                        continue;
                    }
                    // memory admission: refuse before the first byte of work when the host is under pressure (the front end
                    // answers 503 `memory_pressure` with Retry-After; the text is the contract: `<code>: retry_after=<s>: <why>`)
                    if let Some(governor) = leleka_memory::Governor::global() {
                        let shape = leleka_memory::RequestShape {
                            prompt_tokens: prompt.len() as u64,
                            max_new_tokens: u64::from(request.max_output_tokens),
                            max_context: u64::from(context_tokens),
                        };
                        if let leleka_memory::Admission::Refuse(refusal) = governor.admit(&shape) {
                            let _ = reply.send(Err(BackendError {
                                code: ErrorCode::ResourceExhausted,
                                message: format!("{}: retry_after={}: {}", refusal.code, refusal.retry_after_secs, refusal.message),
                                retryable: refusal.status == 503,
                            }));
                            continue;
                        }
                    }
                    let (sink, stream) = GenerationSink::bounded_channel(QUEUE)
                        .map_err(|_| unavailable("generation queue unavailable"))?;
                    if reply.send(Ok(stream)).is_err() {
                        continue;
                    }
                    let Some(owner) = stack.as_mut() else {
                        let _ = emit_terminal(
                            &sink,
                            GenerationTerminal::Failed {
                                code: ErrorCode::BackendUnavailable,
                                message: "Original serve stack is not available".into(),
                                retryable: false,
                            },
                        );
                        continue;
                    };
                    let result = generate(owner, &tokenizer, &sink, &cancel, shared, eos, &prompt, &request, options.spec_min_p);
                    let terminal = match result {
                        Ok((reason, usage)) => GenerationTerminal::Completed { reason, usage },
                        Err(GenerationFailure::Cancelled) => GenerationTerminal::Cancelled,
                        Err(GenerationFailure::Backend(error)) => GenerationTerminal::Failed {
                            code: error.code,
                            message: error.message,
                            retryable: false,
                        },
                    };
                    let _ = emit_terminal(&sink, terminal);
                    publish_prefix_summary(owner, shared);
                    if let Some(lost) = owner.health() {
                        // a lost physical owner cannot be repaired in place: stop serving, keep the process
                        // alive for an orderly unload
                        use std::io::Write;
                        let _ = writeln!(std::io::stderr().lock(), "leleka-serve stack health: class={lost:?}");
                        shared.ready.store(false, Ordering::Release);
                    }
                }
            }
        }
        shared.ready.store(false, Ordering::Release);
        let stack_closed = match stack.take() {
            Some(stack) => stack.close().map_err(|_| unavailable("Original serve stack cleanup failed")),
            None => Ok(()),
        };
        // the stack's borrow of the context ends with it
        drop(stack);
        let closed = Rc::try_unwrap(context)
            .map_err(|_| unavailable("native context still borrowed"))?
            .close()
            .map_err(|_| unavailable("native context cleanup failed"));
        let closed = closed.and(stack_closed);
        if closed.is_err() {
            shared.shutdown.store(true, Ordering::Release);
        }
        if let Some(reply) = unload_reply {
            let _ = reply.send(closed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> ConfigFacts {
        ConfigFacts { kar_inherited: true, kar_staged: false, mtp: true, kar_expert: false, gguf_ple: false, experimental: false, context_tokens: 32768 }
    }

    #[test]
    fn modes_parse_and_print_symmetrically() {
        for mode in [OriginalServeMode::Auto, OriginalServeMode::Original, OriginalServeMode::Preview] {
            assert_eq!(OriginalServeMode::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(OriginalServeMode::parse("AUTO"), None);
        assert_eq!(OriginalServeMode::parse(""), None);
    }

    #[test]
    fn auto_takes_the_original_path_only_when_everything_is_sealed_and_fed() {
        assert_eq!(choose(OriginalServeMode::Auto, &facts(), &[]).unwrap(), OriginalServeChoice::Original);
        let OriginalServeChoice::Preview { reason } = choose(OriginalServeMode::Auto, &facts(), &["router", "head"]).unwrap() else {
            panic!("an unsealed build must stay on the preview path");
        };
        assert!(reason.contains("router") && reason.contains("head"), "{reason}");
        // the experimental GGUF-PLE opt-in lets the Original path start without an archive, and only that
        let gguf = ConfigFacts { kar_inherited: false, gguf_ple: true, ..facts() };
        assert_eq!(choose(OriginalServeMode::Auto, &gguf, &[]).unwrap(), OriginalServeChoice::Original);
        assert_eq!(choose(OriginalServeMode::Original, &gguf, &[]).unwrap(), OriginalServeChoice::Original);
        assert!(matches!(
            choose(OriginalServeMode::Auto, &ConfigFacts { kar_staged: true, ..gguf }, &[]).unwrap(),
            OriginalServeChoice::Preview { .. }
        ));
        assert!(matches!(
            choose(OriginalServeMode::Auto, &ConfigFacts { mtp: false, ..gguf }, &[]).unwrap(),
            OriginalServeChoice::Preview { .. }
        ));
        for broken in [
            ConfigFacts { kar_inherited: false, ..facts() },
            ConfigFacts { kar_staged: true, ..facts() },
            ConfigFacts { mtp: false, ..facts() },
            ConfigFacts { kar_expert: true, ..facts() },
            ConfigFacts { experimental: true, ..facts() },
            ConfigFacts { context_tokens: 0, ..facts() },
            ConfigFacts { context_tokens: 262_145, ..facts() },
        ] {
            assert!(matches!(choose(OriginalServeMode::Auto, &broken, &[]).unwrap(), OriginalServeChoice::Preview { .. }), "{broken:?}");
        }
    }

    #[test]
    fn explicit_original_never_falls_back_and_names_what_is_missing() {
        assert_eq!(choose(OriginalServeMode::Original, &facts(), &[]).unwrap(), OriginalServeChoice::Original);
        let missing = choose(OriginalServeMode::Original, &facts(), &["ple_layer1", "hc_read"]).unwrap_err();
        assert!(missing.message.contains("ple_layer1") && missing.message.contains("hc_read"), "{}", missing.message);
        let expert = choose(OriginalServeMode::Original, &ConfigFacts { kar_expert: true, ..facts() }, &[]).unwrap_err();
        assert!(expert.message.contains("KAR expert source"), "{}", expert.message);
        let kar = choose(OriginalServeMode::Original, &ConfigFacts { kar_inherited: false, ..facts() }, &[]).unwrap_err();
        assert!(kar.message.contains("KAR archive"), "{}", kar.message);
        let mtp = choose(OriginalServeMode::Original, &ConfigFacts { mtp: false, ..facts() }, &[]).unwrap_err();
        assert!(mtp.message.contains("MTP"), "{}", mtp.message);
    }

    #[test]
    fn preview_is_never_overridden() {
        assert!(matches!(choose(OriginalServeMode::Preview, &facts(), &[]).unwrap(), OriginalServeChoice::Preview { .. }));
    }

    #[test]
    fn options_validation_bounds_the_chunk_and_the_floor() {
        assert!(OriginalServeOptions::default().validate().is_ok());
        for capacity in [256usize, 2048, 8192] {
            assert!(OriginalServeOptions { prefill_capacity: Some(capacity), ..Default::default() }.validate().is_ok());
        }
        for capacity in [0usize, 100, 16384] {
            assert!(OriginalServeOptions { prefill_capacity: Some(capacity), ..Default::default() }.validate().is_err());
        }
        for floor in [-0.1f32, 1.1, f32::NAN] {
            assert!(OriginalServeOptions { spec_min_p: floor, ..Default::default() }.validate().is_err());
        }
        assert!(OriginalServeOptions { mtp_rt_directory: Some(PathBuf::new()), ..Default::default() }.validate().is_err());
    }

    #[test]
    fn the_conversation_cache_is_on_by_default_and_maps_the_original_flags() {
        let defaults = OriginalServeOptions::default();
        assert_eq!(defaults.conversation().map(|c| c.prompt_cache), Some(6), "--prompt-cache 6 by default");
        assert!(OriginalServeOptions { prompt_cache: 0, ..Default::default() }.conversation().is_none(), "--prompt-cache 0 turns it off");
        let on = OriginalServeOptions { prompt_cache: 6, prompt_cache_every: 0, turn_token: None, ..Default::default() };
        assert!(on.validate().is_ok());
        let config = on.conversation().expect("--prompt-cache 6 turns the cache on");
        assert_eq!((config.prompt_cache, config.prompt_cache_every, config.prompt_cache_root, config.turn_token), (6, 0, 2048, None));
        assert!(OriginalServeOptions { prompt_cache: 65, ..Default::default() }.validate().is_err());
        assert!(OriginalServeOptions { turn_token: Some(248_320), ..Default::default() }.validate().is_err());
    }

    #[test]
    fn the_request_fits_only_with_the_eight_cell_slack() {
        assert!(context_fits(100, 20, 128));
        assert!(!context_fits(100, 21, 128));
        assert!(!context_fits(usize::MAX, 1, 128));
        assert!(!context_fits(1, usize::MAX, 128));
    }
}
