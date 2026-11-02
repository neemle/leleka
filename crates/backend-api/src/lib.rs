//! Versioned, runtime-independent contract between Leleka and inference backends.
//!
//! This crate deliberately contains no CUDA, model loader, Strata, or Python
//! dependency. It defines the boundary those implementations must satisfy.

use std::fmt;
use std::sync::mpsc::{self, Receiver, RecvError, SendError, Sender, SyncSender, TrySendError};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

mod load_mode;
mod recent_ids;
#[cfg(feature = "scripted")]
pub mod scripted;
pub use load_mode::{InferenceMode, KarExpertLoad, KarPrefillMode, LOAD_CONFIG_VERSION};
pub use recent_ids::{DEFAULT_RECENT_IDS, RecentIds};

/// The most output tokens one generation may ask for. A single agent turn that writes a whole source file in one tool call
/// needs well over the 4,096 this used to be (found by the Codex run of the e2e job 943: three 4,096-token turns in a row
/// ended the session); 32,768 is the default budget of the HTTP layer.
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

impl BackendIdentity {
    pub fn supports_current_api(&self) -> bool {
        self.api_version == BACKEND_API_VERSION
    }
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

impl ModelDescriptor {
    pub fn validate(&self) -> Result<(), ContractError> {
        for (field, value) in [
            ("family", self.family.as_str()),
            ("architecture", self.architecture.as_str()),
            ("weight_format", self.weight_format.as_str()),
        ] {
            if value.is_empty()
                || value
                    .chars()
                    .any(|ch| ch.is_whitespace() || ch.is_control())
            {
                return Err(ContractError::InvalidField(field));
            }
        }
        let Some(hex) = self.artifact_digest.strip_prefix("sha256:") else {
            return Err(ContractError::InvalidField("artifact_digest"));
        };
        if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(ContractError::InvalidField("artifact_digest"));
        }
        Ok(())
    }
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

impl BackendCapabilities {
    /// Refuse malformed descriptors and combinations not explicitly advertised.
    ///
    /// This checks declared compatibility only; it does not verify artifact bytes
    /// or admit memory, concurrency, hardware, or an experimental runtime mode.
    pub fn supports(&self, model: &ModelDescriptor) -> bool {
        model.validate().is_ok()
            && self.supported_models.iter().any(|supported| {
                supported.family == model.family
                    && supported.architecture == model.architecture
                    && supported.weight_format == model.weight_format
            })
    }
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

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidField(field) => write!(f, "invalid {field}"),
            Self::UnsupportedApiVersion(version) => {
                write!(f, "backend API version {version} is unsupported")
            }
            Self::GenerationAlreadyTerminal => {
                f.write_str("generation already has a terminal event")
            }
            Self::GenerationBackpressure => f.write_str("generation event queue is full"),
            Self::GenerationClosed => f.write_str("generation event stream is closed"),
        }
    }
}

impl std::error::Error for ContractError {}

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
    /// JSON report of the backend's memory governor (`docs/memory-safety.md`): the pressure level and Retry-After the front end gates
    /// requests with, the plan, the allocation inventory and the counters. `None`: this backend has no governor (the default).
    /// Cheap and non-blocking by contract (the text was rendered by the governor's own thread).
    fn memory_report(&self) -> Option<String> {
        None
    }
    /// JSON telemetry of the backend for the operator (`leleka status`): GPU load and VRAM, host RAM, CPU cores in use, prefill and
    /// decode tokens per second, prefix-cache hits and the context in use. `None`: this backend reports none (the default).
    /// Cheap and non-blocking by contract (the text was rendered by the backend's sampler thread).
    fn telemetry_report(&self) -> Option<String> {
        None
    }
    /// Change the inference settings of a running engine (context length, caches, resources) by reopening its serve stack without
    /// reloading the model. `settings_json` is a JSON object whose members are all optional; the reply is the effective settings as
    /// JSON. Refused while a generation is active. The default: not supported.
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

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}

impl std::error::Error for BackendError {}

/// Producer side of a generation stream. It serializes sends and allows only
/// one terminal event; deltas after completion are rejected.
pub struct GenerationSink {
    sender: EventSender,
    receiver_closed: Arc<AtomicBool>,
    terminal_sent: Mutex<bool>,
}

impl GenerationSink {
    pub fn channel() -> (Self, GenerationStream) {
        let (sender, receiver) = mpsc::channel();
        let closed = Arc::new(AtomicBool::new(false));
        (
            Self {
                sender: EventSender::Unbounded(sender),
                receiver_closed: Arc::clone(&closed),
                terminal_sent: Mutex::new(false),
            },
            GenerationStream {
                receiver,
                receiver_closed: closed,
                terminal_seen: false,
            },
        )
    }

    /// A finite event queue of 1..=16 events; invalid capacities are refused
    /// before the channel can allocate or become a rendezvous channel.
    pub fn bounded_channel(capacity: usize) -> Result<(Self, GenerationStream), ContractError> {
        if !(1..=16).contains(&capacity) {
            return Err(ContractError::InvalidField("event_capacity"));
        }
        let (sender, receiver) = mpsc::sync_channel(capacity);
        let closed = Arc::new(AtomicBool::new(false));
        Ok((
            Self {
                sender: EventSender::Bounded(sender),
                receiver_closed: Arc::clone(&closed),
                terminal_sent: Mutex::new(false),
            },
            GenerationStream {
                receiver,
                receiver_closed: closed,
                terminal_seen: false,
            },
        ))
    }

    /// Receiver destruction is observable without sending a token/event.
    pub fn is_closed(&self) -> bool {
        self.receiver_closed.load(Ordering::Acquire)
    }

    /// Never block cancellation behind a full event queue. A rejected terminal
    /// has not been published and may be retried until capacity becomes available.
    pub fn try_emit(&self, event: GenerationEvent) -> Result<(), ContractError> {
        let is_terminal = matches!(event, GenerationEvent::Terminal(_));
        let mut terminal_sent = self
            .terminal_sent
            .lock()
            .map_err(|_| ContractError::GenerationClosed)?;
        if *terminal_sent {
            return Err(ContractError::GenerationAlreadyTerminal);
        }
        match &self.sender {
            EventSender::Unbounded(sender) => sender
                .send(event)
                .map_err(|_| ContractError::GenerationClosed)?,
            EventSender::Bounded(sender) => {
                sender.try_send(event).map_err(|error| match error {
                    TrySendError::Full(_) => ContractError::GenerationBackpressure,
                    TrySendError::Disconnected(_) => ContractError::GenerationClosed,
                })?
            }
        }
        if is_terminal {
            *terminal_sent = true;
        }
        Ok(())
    }

    pub fn emit(&self, event: GenerationEvent) -> Result<(), ContractError> {
        let is_terminal = matches!(event, GenerationEvent::Terminal(_));
        let mut terminal_sent = self.terminal_sent.lock().expect("generation lock poisoned");
        if *terminal_sent {
            return Err(ContractError::GenerationAlreadyTerminal);
        }
        match &self.sender {
            EventSender::Unbounded(sender) => sender.send(event),
            EventSender::Bounded(sender) => sender.send(event),
        }
        .map_err(|SendError(_)| ContractError::GenerationClosed)?;
        if is_terminal {
            *terminal_sent = true;
        }
        Ok(())
    }

    pub fn complete(&self, reason: FinishReason, usage: Usage) -> Result<(), ContractError> {
        self.emit(GenerationEvent::Terminal(GenerationTerminal::Completed {
            reason,
            usage,
        }))
    }

    pub fn fail(
        &self,
        code: ErrorCode,
        message: impl Into<String>,
        retryable: bool,
    ) -> Result<(), ContractError> {
        self.emit(GenerationEvent::Terminal(GenerationTerminal::Failed {
            code,
            message: message.into(),
            retryable,
        }))
    }

    pub fn cancel(&self) -> Result<(), ContractError> {
        self.emit(GenerationEvent::Terminal(GenerationTerminal::Cancelled))
    }
}

enum EventSender {
    Unbounded(Sender<GenerationEvent>),
    Bounded(SyncSender<GenerationEvent>),
}

/// Consumer side. End-of-channel without a terminal event is a protocol error.
pub struct GenerationStream {
    receiver: Receiver<GenerationEvent>,
    receiver_closed: Arc<AtomicBool>,
    terminal_seen: bool,
}

impl Drop for GenerationStream {
    fn drop(&mut self) {
        self.receiver_closed.store(true, Ordering::Release);
    }
}

impl GenerationStream {
    pub fn recv(&mut self) -> Result<Option<GenerationEvent>, StreamError> {
        if self.terminal_seen {
            return Ok(None);
        }
        match self.receiver.recv() {
            Ok(event) => {
                if matches!(event, GenerationEvent::Terminal(_)) {
                    self.terminal_seen = true;
                }
                Ok(Some(event))
            }
            Err(RecvError) => Err(StreamError::MissingTerminal),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StreamError {
    MissingTerminal,
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingTerminal => {
                f.write_str("generation stream closed without a terminal event")
            }
        }
    }
}

impl std::error::Error for StreamError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_queue_backpressure_does_not_commit_terminal() {
        let (sink, mut stream) = GenerationSink::bounded_channel(1).unwrap();
        sink.try_emit(GenerationEvent::TextDelta {
            text: "synthetic".into(),
        })
        .unwrap();
        let terminal = GenerationEvent::Terminal(GenerationTerminal::Cancelled);
        assert_eq!(
            sink.try_emit(terminal.clone()),
            Err(ContractError::GenerationBackpressure)
        );
        assert!(matches!(
            stream.recv().unwrap(),
            Some(GenerationEvent::TextDelta { .. })
        ));
        sink.try_emit(terminal).unwrap();
        assert_eq!(
            sink.try_emit(GenerationEvent::Usage(Usage::default())),
            Err(ContractError::GenerationAlreadyTerminal)
        );
        assert!(matches!(
            stream.recv().unwrap(),
            Some(GenerationEvent::Terminal(_))
        ));
        assert_eq!(stream.recv().unwrap(), None);
    }
    #[test]
    fn bounded_consumer_drop_is_observable_without_a_send() {
        assert!(GenerationSink::bounded_channel(0).is_err());
        assert!(GenerationSink::bounded_channel(17).is_err());
        assert!(GenerationSink::bounded_channel(usize::MAX).is_err());
        let (sink, stream) = GenerationSink::bounded_channel(1).unwrap();
        assert!(!sink.is_closed());
        drop(stream);
        assert!(sink.is_closed());
        assert_eq!(
            sink.try_emit(GenerationEvent::Terminal(GenerationTerminal::Cancelled)),
            Err(ContractError::GenerationClosed)
        );
    }

    fn model() -> ModelDescriptor {
        ModelDescriptor {
            family: "fixture_alpha".into(),
            architecture: "fixture_arch_a".into(),
            artifact_digest: format!("sha256:{}", "a".repeat(64)),
            weight_format: "fixture:format_a".into(),
        }
    }

    #[test]
    fn descriptor_requires_exact_sha256_digest() {
        let mut descriptor = model();
        assert!(descriptor.validate().is_ok());
        descriptor.artifact_digest = "sha256:abc".into();
        assert_eq!(
            descriptor.validate(),
            Err(ContractError::InvalidField("artifact_digest"))
        );
    }

    fn capabilities() -> BackendCapabilities {
        BackendCapabilities {
            supported_models: vec![
                SupportedModelTuple {
                    family: "fixture_alpha".into(),
                    architecture: "fixture_arch_a".into(),
                    weight_format: "fixture:format_a".into(),
                },
                SupportedModelTuple {
                    family: "fixture_beta".into(),
                    architecture: "fixture_arch_b".into(),
                    weight_format: "fixture:format_b".into(),
                },
            ],
            max_concurrent_generations: 2,
            supports_cancellation: true,
            supports_tool_call_streaming: true,
        }
    }

    #[test]
    fn capabilities_admit_only_explicit_tuples_not_their_cartesian_product() {
        let capabilities = capabilities();
        let mut admitted = 0;
        for family in ["fixture_alpha", "fixture_beta"] {
            for architecture in ["fixture_arch_a", "fixture_arch_b"] {
                for weight_format in ["fixture:format_a", "fixture:format_b"] {
                    let descriptor = ModelDescriptor {
                        family: family.into(),
                        architecture: architecture.into(),
                        weight_format: weight_format.into(),
                        ..model()
                    };
                    let expected = matches!(
                        (family, architecture, weight_format),
                        ("fixture_alpha", "fixture_arch_a", "fixture:format_a")
                            | ("fixture_beta", "fixture_arch_b", "fixture:format_b")
                    );
                    let actual = capabilities.supports(&descriptor);
                    assert_eq!(actual, expected, "{descriptor:?}");
                    admitted += usize::from(actual);
                }
            }
        }
        assert_eq!(admitted, 2);
        for unknown in [
            ModelDescriptor {
                family: "fixture_unknown".into(),
                ..model()
            },
            ModelDescriptor {
                architecture: "fixture_arch_unknown".into(),
                ..model()
            },
            ModelDescriptor {
                weight_format: "fixture:unknown".into(),
                ..model()
            },
        ] {
            assert!(!capabilities.supports(&unknown));
        }
    }

    #[test]
    fn empty_capabilities_advertise_no_models() {
        assert!(!BackendCapabilities::default().supports(&model()));
        let empty = BackendCapabilities {
            supported_models: Vec::new(),
            ..capabilities()
        };
        assert!(!empty.supports(&model()));
    }

    #[test]
    fn invalid_digests_are_refused_even_for_an_explicit_tuple() {
        for digest in [
            String::new(),
            "sha256:abc".into(),
            format!("sha256:{}", "a".repeat(63)),
            format!("sha256:{}", "a".repeat(65)),
            format!("sha256:{}", "z".repeat(64)),
            format!("SHA256:{}", "a".repeat(64)),
            format!("sha256:{} ", "a".repeat(64)),
        ] {
            let descriptor = ModelDescriptor {
                artifact_digest: digest,
                ..model()
            };
            assert_eq!(
                descriptor.validate(),
                Err(ContractError::InvalidField("artifact_digest"))
            );
            assert!(!capabilities().supports(&descriptor));
        }
    }

    #[test]
    fn malformed_fields_cannot_be_admitted_even_if_a_backend_lists_them() {
        for invalid in [
            "",
            " ",
            "fixture alpha",
            " fixture",
            "fixture ",
            "fixture\n",
            "fixture\0",
        ] {
            for field in ["family", "architecture", "weight_format"] {
                let mut descriptor = model();
                let mut capabilities = capabilities();
                let supported = &mut capabilities.supported_models[0];
                match field {
                    "family" => {
                        descriptor.family = invalid.into();
                        supported.family = invalid.into();
                    }
                    "architecture" => {
                        descriptor.architecture = invalid.into();
                        supported.architecture = invalid.into();
                    }
                    "weight_format" => {
                        descriptor.weight_format = invalid.into();
                        supported.weight_format = invalid.into();
                    }
                    _ => unreachable!(),
                }
                assert_eq!(
                    descriptor.validate(),
                    Err(ContractError::InvalidField(field))
                );
                assert!(!capabilities.supports(&descriptor), "{field}: {invalid:?}");
            }
        }
    }

    #[test]
    fn supported_tuple_does_not_pin_or_verify_artifact_bytes() {
        let descriptor = ModelDescriptor {
            artifact_digest: format!("sha256:{}", "b".repeat(64)),
            ..model()
        };
        assert!(capabilities().supports(&descriptor));
    }

    #[test]
    fn backend_api_version_is_explicit_and_exact() {
        let current = BackendIdentity {
            name: "test".into(),
            implementation_version: "0.1.0".into(),
            api_version: BACKEND_API_VERSION,
        };
        assert!(current.supports_current_api());
        assert_eq!(BACKEND_API_VERSION, 2);
        for api_version in [0, 1, 3, u16::MAX] {
            let incompatible = BackendIdentity {
                api_version,
                ..current.clone()
            };
            assert!(!incompatible.supports_current_api());
        }
    }

    #[test]
    fn stream_accepts_deltas_then_exactly_one_terminal() {
        let (sink, mut stream) = GenerationSink::channel();
        sink.emit(GenerationEvent::TextDelta { text: "hi".into() })
            .unwrap();
        sink.complete(FinishReason::Stop, Usage::default()).unwrap();
        assert_eq!(sink.cancel(), Err(ContractError::GenerationAlreadyTerminal));
        assert!(matches!(
            stream.recv().unwrap(),
            Some(GenerationEvent::TextDelta { .. })
        ));
        assert!(matches!(
            stream.recv().unwrap(),
            Some(GenerationEvent::Terminal(_))
        ));
        assert_eq!(stream.recv().unwrap(), None);
    }

    #[test]
    fn dropped_producer_without_terminal_is_detected() {
        let (sink, mut stream) = GenerationSink::channel();
        sink.emit(GenerationEvent::Usage(Usage::default())).unwrap();
        drop(sink);
        assert!(matches!(
            stream.recv().unwrap(),
            Some(GenerationEvent::Usage(_))
        ));
        assert_eq!(stream.recv(), Err(StreamError::MissingTerminal));
    }

    #[test]
    fn deltas_after_terminal_are_rejected() {
        let (sink, _stream) = GenerationSink::channel();
        sink.cancel().unwrap();
        assert_eq!(
            sink.emit(GenerationEvent::TextDelta {
                text: "late".into()
            }),
            Err(ContractError::GenerationAlreadyTerminal)
        );
    }
}
