//! The data of the backend contract: `MAX_OUTPUT_TOKENS`, `BACKEND_API_VERSION`, the model descriptor and runtime
//! config, the generation request with its sampling options, usage and finish reasons.
//! Apart from `generation_stream`, which is the streaming side of the same contract.

use super::{Arc, AtomicBool, EventSender, GenerationStream, InferenceMode, Mutex};

/// The most output tokens one generation may ask for. A single agent turn that writes a whole source file in one tool
/// call needs well over the 4,096 this used to be (found by the Codex run of the e2e job 943: three 4,096-token turns
/// in a row ended the session); 32,768 is the default budget of the HTTP layer.
pub const MAX_OUTPUT_TOKENS: u32 = 32_768;

/// Version understood by this crate and advertised in [`BackendIdentity`].
// Version 2 replaces independent capability axes with explicit model tuples.
// Version 1 identities must be refused rather than reinterpreted as version 2.
pub const BACKEND_API_VERSION: u16 = 2;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendIdentity {
    pub name: String,
    pub implementation_version: String,
    pub api_version: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelDescriptor {
    /// Stable family identifier, for example `qwen3_moe` or `mixtral`.
    pub family: String,
    /// Architecture revision understood by the backend.
    pub architecture: String,
    /// Exact model artifact digest, formatted as `sha256:<hex>`.
    pub artifact_digest: String,
    /// Weight format and quantization, for example `gguf:iq3_s`.
    pub weight_format: String,
}

/// One explicitly supported family, architecture and weight format combination.
///
/// Advertising two tuples does not advertise any combination of their fields.
/// An artifact digest is supplied by the descriptor and verified during loading.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SupportedModelTuple {
    pub family: String,
    pub architecture: String,
    pub weight_format: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BackendCapabilities {
    /// Exact supported combinations. An empty list advertises no model support.
    pub supported_models: Vec<SupportedModelTuple>,
    pub max_concurrent_generations: usize,
    pub supports_cancellation: bool,
    pub supports_tool_call_streaming: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuntimeConfig {
    /// Version of the operator's load configuration, separate from transport.
    pub load_config_version: u16,
    /// Fixed for this load; experimental consent never selects a mode.
    pub inference_mode: InferenceMode,
    /// Requested GPU memory ceiling in bytes. `None` leaves policy to the host.
    pub gpu_memory_limit_bytes: Option<u64>,
    /// Whether the caller explicitly permits an experimental/lossy path.
    pub allow_experimental: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedModel {
    pub handle: String,
    pub descriptor: ModelDescriptor,
    pub load_config_version: u16,
    /// The path actually admitted, not merely a requested or available option.
    pub effective_mode: InferenceMode,
    /// Verified model/profile/archive/implementation identity used by caches.
    pub mode_identity_digest: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationRequest {
    pub request_id: String,
    pub prompt: String,
    pub max_output_tokens: u32,
    /// Thousandths; 0 is greedy.
    pub temperature_milli: u32,
    /// Remaining sampling controls. All-`None` keeps the Original defaults.
    pub sampling: SamplingOptions,
}

/// Sampling controls beyond temperature, as the Original serving layer takes them.
/// Fractions are fixed-point millionths so a request stays `Eq`; the runtime
/// validates ranges (see `leleka-sampler-ref`). `None` keeps the Original's default.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SamplingOptions {
    /// `0..=1_000_000`; 1_000_000 disables nucleus filtering.
    pub top_p_micro: Option<u32>,
    /// Integer; 0 or above 64 selects the widest list (64).
    pub top_k: Option<u32>,
    /// `0..=1_000_000`.
    pub min_p_micro: Option<u32>,
    /// `> 0`; 1_000_000 is off.
    pub repetition_penalty_micro: Option<u32>,
    /// `-2_000_000..=2_000_000`.
    pub frequency_penalty_micro: Option<i32>,
    /// `-2_000_000..=2_000_000`.
    pub presence_penalty_micro: Option<i32>,
    pub penalty_last_n: Option<u32>,
    /// `None` or 0 draws a fresh seed per request.
    pub seed: Option<u64>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reused_input_tokens: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ErrorCode {
    InvalidRequest,
    UnsupportedModel,
    ResourceExhausted,
    BackendUnavailable,
    Internal,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GenerationEvent {
    TextDelta {
        text: String,
    },
    ToolCallDelta {
        index: u32,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: String,
    },
    Usage(Usage),
    Terminal(GenerationTerminal),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GenerationTerminal {
    Completed {
        reason: FinishReason,
        usage: Usage,
    },
    Failed {
        code: ErrorCode,
        message: String,
        retryable: bool,
    },
    Cancelled,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ContractError {
    InvalidField(&'static str),
    UnsupportedApiVersion(u16),
    GenerationAlreadyTerminal,
    GenerationClosed,
    GenerationBackpressure,
}

/// Implemented by runtime backends. A backend must not advertise a model tuple
/// until it can load and serve that combination with the declared semantics.
pub trait Backend: Send {
    fn identity(&self) -> BackendIdentity;
    fn capabilities(&self) -> BackendCapabilities;
    fn load(
        &mut self,
        model: ModelDescriptor,
        config: RuntimeConfig,
    ) -> Result<LoadedModel, BackendError>;
    fn start_generation(
        &mut self,
        model: &LoadedModel,
        request: GenerationRequest,
    ) -> Result<GenerationStream, BackendError>;
    fn cancel(&mut self, request_id: &str) -> Result<(), BackendError>;
    fn unload(&mut self, model: LoadedModel) -> Result<(), BackendError>;
    /// JSON summary of the backend's cross-session prefix cache for a pool router (`docs/prefix-cache.md`,
    /// "Pool protocol"): the checkpoint heads it holds as block-hash-chain values with the tokens each covers.
    /// `None`: no such cache (the default), or nothing to report yet. Cheap and non-blocking by contract.
    fn prefix_cache_summary(&self) -> Option<String> {
        None
    }
    /// JSON report of the backend's memory governor (`docs/memory-safety.md`): the pressure level and Retry-After the
    /// front end gates requests with, the plan, the allocation inventory and the counters. `None`: this backend has no
    /// governor (the default). Cheap and non-blocking by contract (the text was rendered by the governor's own thread).
    fn memory_report(&self) -> Option<String> {
        None
    }
    /// JSON telemetry of the backend for the operator (`leleka status`): GPU load and VRAM, host RAM, CPU cores in use,
    /// prefill and decode tokens per second, prefix-cache hits and the context in use. `None`: this backend reports
    /// none (the default). Cheap and non-blocking by contract (the text was rendered by the backend's sampler thread).
    fn telemetry_report(&self) -> Option<String> {
        None
    }
    /// Change the inference settings of a running engine (context length, caches, resources) by reopening its serve
    /// stack without reloading the model. `settings_json` is a JSON object whose members are all optional; the reply is
    /// the effective settings as JSON. Refused while a generation is active. The default: not supported.
    fn reconfigure(&mut self, _settings_json: &str) -> Result<String, BackendError> {
        Err(BackendError {
            code: ErrorCode::UnsupportedModel,
            message: "this backend cannot be reconfigured at run time".into(),
            retryable: false,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendError {
    pub code: ErrorCode,
    pub message: String,
    pub retryable: bool,
}

/// Producer side of a generation stream. It serializes sends and allows only
/// one terminal event; deltas after completion are rejected.
pub struct GenerationSink {
    pub(super) sender: EventSender,
    pub(super) receiver_closed: Arc<AtomicBool>,
    pub(super) terminal_sent: Mutex<bool>,
}
