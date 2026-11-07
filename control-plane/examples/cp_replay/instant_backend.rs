//! The instant in-process backend: scripted replies with a configurable engine delay and delta gap.

use super::*;

/// Nanoseconds since the process epoch, shared by the engine thread and the client.
pub fn now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[derive(Default)]
pub struct EngineMarks {
    pub received: AtomicU64,
    pub first_delta: AtomicU64,
    pub terminal: AtomicU64,
    pub prompt_bytes: AtomicU64,
    pub prompt_hash: AtomicU64,
    /// The last prompt text, kept only when `--verify` asks for it.
    pub last_prompt: Mutex<Option<String>>,
}

pub(super) static KEEP_PROMPT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// How long the instant engine waits after taking the prompt before its first token (a real engine needs far longer;
/// the wait lets the response's opening events leave first, as they do in production).
pub(super) static ENGINE_DELAY_MS: AtomicU64 = AtomicU64::new(20);

/// Pause between two text deltas (a real engine delivers a few tokens per round, tens of ms apart; with no pause the
/// host pipeline would be measured while it drains a backlog).
pub(super) static DELTA_GAP_US: AtomicU64 = AtomicU64::new(1000);

pub(super) fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    hash
}

pub(super) fn reply_text() -> String {
    let reasoning = "The task needs a look at the current state of the repository before anything is changed. \
        I will list the files, check the git status and then open the module that the failing test exercises. \
        The previous command output shows that the test suite is red because the handler returns a 500 instead \
        of a 404 for a missing customer, so the fix is probably in the router or in the error mapping. \
        Let me inspect both with one command and then decide on the patch. ";
    let mut text = reasoning.repeat(3);
    text.push_str(
        "\n</think>\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\nls -la && git status --short && sed -n \
        '1,120p' router.py\n</parameter>\n</function>\n</tool_call>",
    );
    text
}

/// Stamps the arrival of the prompt and records its size, hash and (for `--verify`) text.
fn record_request(marks: &EngineMarks, request: &GenerationRequest) {
    marks.received.store(now_ns(), Ordering::SeqCst);
    marks
        .prompt_bytes
        .store(request.prompt.len() as u64, Ordering::SeqCst);
    marks
        .prompt_hash
        .store(fnv(request.prompt.as_bytes()), Ordering::SeqCst);
    if KEEP_PROMPT.load(Ordering::Relaxed) {
        *marks.last_prompt.lock().unwrap() = Some(request.prompt.clone());
    }
}

/// Streams `reply` into `sink` from a thread, after the engine delay and with the gap between deltas.
fn spawn_reply(reply: Vec<String>, marks: Arc<EngineMarks>, sink: GenerationSink, input: u64) {
    let delay = ENGINE_DELAY_MS.load(Ordering::Relaxed);
    let gap = DELTA_GAP_US.load(Ordering::Relaxed);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(delay));
        for (at, piece) in reply.into_iter().enumerate() {
            if at == 0 {
                marks.first_delta.store(now_ns(), Ordering::SeqCst);
            } else if gap > 0 {
                std::thread::sleep(Duration::from_micros(gap));
            }
            if sink
                .emit(GenerationEvent::TextDelta { text: piece })
                .is_err()
            {
                return;
            }
        }
        marks.terminal.store(now_ns(), Ordering::SeqCst);
        let _ = sink.complete(
            FinishReason::Stop,
            Usage {
                input_tokens: input,
                output_tokens: 420,
                reused_input_tokens: input * 97 / 100,
            },
        );
    });
}

/// An engine with no latency: it records when it got the prompt and answers at once.
pub struct InstantBackend {
    pub(super) descriptor: leleka_backend_api::ModelDescriptor,
    pub(super) marks: Arc<EngineMarks>,
    pub(super) ready: bool,
    pub(super) reply: Vec<String>,
}

impl InstantBackend {
    pub fn new(marks: Arc<EngineMarks>) -> Self {
        let text = reply_text();
        let mut pieces = Vec::new();
        let mut current = String::new();
        for ch in text.chars() {
            current.push(ch);
            if current.len() >= 24 {
                pieces.push(std::mem::take(&mut current));
            }
        }
        if !current.is_empty() {
            pieces.push(current);
        }
        Self {
            descriptor: leleka_backend_api::scripted::ScriptedEngine::fixture_descriptor(),
            marks,
            ready: false,
            reply: pieces,
        }
    }
}

impl Backend for InstantBackend {
    fn identity(&self) -> BackendIdentity {
        BackendIdentity {
            name: "instant".into(),
            implementation_version: "bench".into(),
            api_version: leleka_backend_api::BACKEND_API_VERSION,
        }
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supported_models: if self.ready {
                vec![SupportedModelTuple {
                    family: self.descriptor.family.clone(),
                    architecture: self.descriptor.architecture.clone(),
                    weight_format: self.descriptor.weight_format.clone(),
                }]
            } else {
                Vec::new()
            },
            max_concurrent_generations: 1,
            supports_cancellation: true,
            supports_tool_call_streaming: false,
        }
    }

    fn load(
        &mut self,
        model: leleka_backend_api::ModelDescriptor,
        config: RuntimeConfig,
    ) -> Result<LoadedModel, BackendError> {
        self.ready = true;
        Ok(LoadedModel {
            handle: "instant-handle".into(),
            descriptor: model,
            load_config_version: config.load_config_version,
            effective_mode: config.inference_mode,
            mode_identity_digest: format!("sha256:{}", "d".repeat(64)),
        })
    }

    fn start_generation(
        &mut self,
        _model: &LoadedModel,
        request: GenerationRequest,
    ) -> Result<GenerationStream, BackendError> {
        record_request(&self.marks, &request);
        let (sink, stream) = GenerationSink::channel();
        let input = (request.prompt.len() / 4) as u64;
        spawn_reply(self.reply.clone(), Arc::clone(&self.marks), sink, input);
        Ok(stream)
    }

    fn cancel(&mut self, _request_id: &str) -> Result<(), BackendError> {
        Ok(())
    }

    fn unload(&mut self, _model: LoadedModel) -> Result<(), BackendError> {
        Ok(())
    }
}
