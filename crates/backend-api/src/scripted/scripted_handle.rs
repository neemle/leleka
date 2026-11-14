//! What a test writes against the scripted engine: the `Script` builders (deltas, then a stop, a failure, a dead engine
//! or silence), the engine constructor, and the `ScriptedHandle` that queues scripts, records the requests, loads and
//! cancels, and restarts or reloads the engine.

use super::{
    Arc, AtomicBool, AtomicU64, BackendError, ErrorCode, FinishReason, GenerationRequest, ModelDescriptor, Mutex,
    Ordering, RuntimeConfig, Script, ScriptedEngine, ScriptedHandle, Shared, Step, Usage, VecDeque,
};

impl Script {
    pub fn new(steps: Vec<Step>) -> Self {
        Self { steps }
    }

    /// The deltas, then a `Stop` terminal with the given usage.
    pub fn stop_with(chunks: &[&str], usage: Usage) -> Self {
        Self::finishing(chunks, FinishReason::Stop, usage)
    }

    /// The deltas, then a terminal with the given reason.
    pub fn finishing(chunks: &[&str], reason: FinishReason, usage: Usage) -> Self {
        let mut steps: Vec<Step> = chunks.iter().map(|c| Step::Text((*c).to_owned())).collect();
        steps.push(Step::Finish { reason, usage });
        Self { steps }
    }

    /// The deltas, then the engine dies.
    pub fn dying_after(chunks: &[&str]) -> Self {
        let mut steps: Vec<Step> = chunks.iter().map(|c| Step::Text((*c).to_owned())).collect();
        steps.push(Step::DropWithoutTerminal);
        Self { steps }
    }

    /// The deltas, then a failed terminal.
    pub fn failing_after(chunks: &[&str], code: ErrorCode, message: &str) -> Self {
        let mut steps: Vec<Step> = chunks.iter().map(|c| Step::Text((*c).to_owned())).collect();
        steps.push(Step::Fail {
            code,
            message: message.to_owned(),
            retryable: false,
        });
        Self { steps }
    }

    /// The deltas, then silence until the generation is cancelled.
    pub fn hanging_after(chunks: &[&str]) -> Self {
        let mut steps: Vec<Step> = chunks.iter().map(|c| Step::Text((*c).to_owned())).collect();
        steps.push(Step::AwaitCancel);
        Self { steps }
    }
}

impl ScriptedEngine {
    /// An engine that is not loaded yet; `load` must be given exactly `descriptor`.
    pub fn new(descriptor: ModelDescriptor) -> (Self, ScriptedHandle) {
        let shared = Arc::new(Shared {
            descriptor,
            ready: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            kill: AtomicBool::new(false),
            down: AtomicBool::new(false),
            queue: Mutex::new(VecDeque::new()),
            responder: Mutex::new(None),
            requests: Mutex::new(Vec::new()),
            cancels: Mutex::new(Vec::new()),
            loads: Mutex::new(Vec::new()),
            active: Mutex::new(None),
            prefix_summary: Mutex::new(None),
            memory_report: Mutex::new(None),
            settings: Mutex::new(Vec::new()),
        });
        (
            Self {
                shared: shared.clone(),
            },
            ScriptedHandle { shared },
        )
    }

    /// A valid descriptor for tests that do not care which model they name.
    pub fn fixture_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            family: "scripted_family".into(),
            architecture: "scripted_arch".into(),
            artifact_digest: format!("sha256:{}", "c".repeat(64)),
            weight_format: "scripted:format".into(),
        }
    }
}

impl ScriptedHandle {
    /// The next generation plays this script (FIFO).
    pub fn push(&self, script: Script) {
        self.shared.queue.lock().unwrap().push_back(script);
    }

    /// Every generation plays what `responder` returns for its request; the FIFO is used only
    /// while no responder is installed.
    pub fn respond_with(
        &self,
        responder: impl FnMut(&GenerationRequest) -> Script + Send + 'static,
    ) {
        *self.shared.responder.lock().unwrap() = Some(Box::new(responder));
    }

    /// Every request accepted so far, in order.
    pub fn requests(&self) -> Vec<GenerationRequest> {
        self.shared.requests.lock().unwrap().clone()
    }

    /// The ids passed to `Backend::cancel`, in order.
    pub fn cancels(&self) -> Vec<String> {
        self.shared.cancels.lock().unwrap().clone()
    }

    pub fn loads(&self) -> Vec<(ModelDescriptor, RuntimeConfig)> {
        self.shared.loads.lock().unwrap().clone()
    }

    /// The engine reports this prefix-cache summary (JSON) from now on; `None` = it has no such cache.
    pub fn set_memory_report(&self, report: Option<String>) {
        *self.shared.memory_report.lock().unwrap() = report;
    }

    pub fn set_prefix_summary(&self, summary: Option<String>) {
        *self.shared.prefix_summary.lock().unwrap() = summary;
    }

    pub fn is_ready(&self) -> bool {
        self.shared.ready.load(Ordering::Acquire)
    }

    pub fn is_generating(&self) -> bool {
        self.shared.active.lock().unwrap().is_some()
    }

    /// The engine process dies: a running generation ends without a terminal event, the model is
    /// no longer loaded and every handle issued before is stale.
    pub fn restart_engine(&self) {
        self.shared.kill.store(true, Ordering::Release);
        self.shared.down.store(true, Ordering::Release);
        self.shared.ready.store(false, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// The engine process is back and has the model loaded again (a new handle, a new epoch).
    pub fn reload_engine(&self) {
        self.shared.kill.store(false, Ordering::Release);
        self.shared.down.store(false, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::AcqRel);
        self.shared.ready.store(true, Ordering::Release);
    }
}

pub(super) fn error(code: ErrorCode, message: &str, retryable: bool) -> BackendError {
    BackendError {
        code,
        message: message.to_owned(),
        retryable,
    }
}

pub(super) fn handle_name(epoch: u64) -> String {
    format!("scripted-handle-{epoch}")
}
