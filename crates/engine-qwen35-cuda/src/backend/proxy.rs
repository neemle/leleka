//! The caller-side handle of the owner actor: shared state, commands and the `Backend` implementation.
use super::{
    ADAPTIVE_SLOTS_EXECUTION, Arc, AtomicBool, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError,
    BackendIdentity, Duration, ErrorCode, EvaluationExecution, GenerationRequest, GenerationStream,
    INTEGER_WINDOWED_EXECUTION, LoadedModel, ModelDescriptor, Mutex, OPTIMIZED_EXECUTION, ORIGINAL_SERVE_EXECUTION,
    Ordering, QUEUED_OWNERS_EXECUTION, RECONFIGURE_TIMEOUT, RECONFIGURING, REPLY_TIMEOUT, RESIDENT_OWNERS_EXECUTION,
    RETAINED_SCRATCH_EXECUTION, Receiver, RecentIds, RuntimeConfig, STREAMED_SPILL_EXECUTION, SupportedModelTuple,
    SyncSender, exhausted, invalid, load_reply_timeout, mpsc, original_serve, unavailable, unsupported,
    validate_handle, validate_kar_selection, validate_load, validate_mtp_selection, validate_request,
};
use leleka_engine_core::host_activity::{HostActivity, WorkHold};

pub(super) struct Active {
    pub(super) id: String,
    pub(super) cancel: Arc<AtomicBool>,
    /// The host is kept awake as long as the request is the active one.
    pub(super) _awake: WorkHold,
}
pub(super) struct Shared {
    pub(super) ready: AtomicBool,
    pub(super) shutdown: AtomicBool,
    pub(super) active: Mutex<Option<Active>>,
    /// Keeps the host awake while a load or a request is in flight.
    pub(super) activity: Arc<HostActivity>,
}

/// The host activity of this system's power requests.
pub(super) fn platform_activity() -> Arc<HostActivity> {
    HostActivity::new(leleka_host_power::platform_power_requests())
}
pub(super) struct Proxy {
    pub(super) tx: SyncSender<Command>,
    pub(super) shared: Arc<Shared>,
    /// The engine's memory services; the status surface reads the governor's published report from them.
    pub(super) memory: leleka_memory::MemoryServices,
    pub(super) seen: RecentIds,
    pub(super) kar_configured: bool,
    pub(super) mtp_configured: bool,
    pub(super) kar_experts_configured: bool,
    pub(super) kar_expert_native_digest: Option<String>,
    pub(super) execution: EvaluationExecution,
    pub(super) optimized_execution: bool,
    pub(super) queued_owners: bool,
    pub(super) streamed_spill: bool,
    pub(super) retained_scratch: bool,
    pub(super) resident_owners: bool,
    pub(super) adaptive_slots: bool,
    pub(super) original_serve: bool,
}
pub(super) type Reply<T> = SyncSender<Result<T, BackendError>>;
pub(super) enum Command {
    Load(ModelDescriptor, RuntimeConfig, Reply<LoadedModel>),
    Generate(LoadedModel, GenerationRequest, Arc<AtomicBool>, Reply<GenerationStream>),
    Unload(LoadedModel, Reply<()>),
    /// New inference settings as a JSON document (`serve_tuning.rs`); the reply is the effective settings.
    Reconfigure(String, Reply<String>),
}
impl Proxy {
    /// The checks a generation request passes before the owner actor is asked to start it.
    fn admit_generation(&self, model: &LoadedModel, request: &GenerationRequest) -> Result<(), BackendError> {
        validate_request(request)?;
        validate_handle(model, self.kar_expert_native_digest.as_deref())?;
        if RECONFIGURING.load(Ordering::Acquire) {
            return Err(BackendError {
                code: ErrorCode::ResourceExhausted,
                message: "reconfiguring: retry_after=30: the engine is being reconfigured".into(),
                retryable: true,
            });
        }
        self.idle()?;
        if !self.shared.ready.load(Ordering::Acquire) {
            return Err(unavailable("native model is not ready"));
        }
        if self.seen.contains(&request.request_id) {
            return Err(invalid("generation request was already accepted"));
        }
        Ok(())
    }
    /// Make this request the active one, the host kept awake with it; the flag cancels it.
    pub(super) fn mark_active(&self, id: &str) -> Result<Arc<AtomicBool>, BackendError> {
        let cancel = Arc::new(AtomicBool::new(false));
        let awake = self.shared.activity.hold();
        *self.shared.active.lock().map_err(|_| unavailable("native owner state unavailable"))? =
            Some(Active { id: id.to_owned(), cancel: Arc::clone(&cancel), _awake: awake });
        Ok(cancel)
    }
    pub(super) fn idle(&self) -> Result<(), BackendError> {
        if self.shared.shutdown.load(Ordering::Acquire) {
            return Err(unavailable("native owner stopped"));
        }
        if self.shared.active.lock().map_err(|_| unavailable("native owner state unavailable"))?.is_some() {
            return Err(exhausted("native generation is active"));
        }
        Ok(())
    }
    pub(super) fn send(&self, command: Command) -> Result<(), BackendError> {
        self.tx.try_send(command).map_err(|error| match error {
            mpsc::TrySendError::Full(_) => exhausted("native control queue is full"),
            mpsc::TrySendError::Disconnected(_) => unavailable("native owner stopped"),
        })
    }
    pub(super) fn wait<T>(&self, reply: Receiver<Result<T, BackendError>>) -> Result<T, BackendError> {
        self.wait_with_timeout(reply, REPLY_TIMEOUT)
    }
    pub(super) fn wait_with_timeout<T>(
        &self,
        reply: Receiver<Result<T, BackendError>>,
        timeout: Duration,
    ) -> Result<T, BackendError> {
        match reply.recv_timeout(timeout) {
            Ok(result) => result,
            Err(_) => {
                // A late/uncertain operation is never retried on this owner.
                self.shared.shutdown.store(true, Ordering::Release);
                cancel_active(&self.shared);
                Err(unavailable("native operation outcome unavailable"))
            }
        }
    }
}
impl Backend for Proxy {
    fn identity(&self) -> BackendIdentity {
        BackendIdentity {
            name: "leleka-native".into(),
            implementation_version: if self.original_serve {
                ORIGINAL_SERVE_EXECUTION.into()
            } else if self.adaptive_slots {
                ADAPTIVE_SLOTS_EXECUTION.into()
            } else if self.resident_owners {
                RESIDENT_OWNERS_EXECUTION.into()
            } else if self.retained_scratch {
                RETAINED_SCRATCH_EXECUTION.into()
            } else if self.streamed_spill {
                STREAMED_SPILL_EXECUTION.into()
            } else if self.queued_owners {
                QUEUED_OWNERS_EXECUTION.into()
            } else if self.optimized_execution {
                OPTIMIZED_EXECUTION.into()
            } else if self.execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr {
                INTEGER_WINDOWED_EXECUTION.into()
            } else {
                "0.1.0-fp16-qsa-explicit-modes".into()
            },
            api_version: BACKEND_API_VERSION,
        }
    }
    fn capabilities(&self) -> BackendCapabilities {
        let models = if self.shared.ready.load(Ordering::Acquire) && !self.shared.shutdown.load(Ordering::Acquire) {
            vec![SupportedModelTuple {
                family: "qwen4exp".into(),
                architecture: "qwen4exp".into(),
                weight_format: "gguf:iq3_s".into(),
            }]
        } else {
            Vec::new()
        };
        BackendCapabilities {
            supported_models: models,
            max_concurrent_generations: 1,
            supports_cancellation: true,
            supports_tool_call_streaming: false,
        }
    }
    fn prefix_cache_summary(&self) -> Option<String> {
        if !self.shared.ready.load(Ordering::Acquire) || self.shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        original_serve::published_prefix_summary()
    }
    fn memory_report(&self) -> Option<String> {
        if self.shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        self.memory.published_report()
    }
    fn telemetry_report(&self) -> Option<String> {
        if self.shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        leleka_memory::telemetry::published_telemetry()
    }
    fn load(&mut self, model: ModelDescriptor, config: RuntimeConfig) -> Result<LoadedModel, BackendError> {
        validate_load(&model, &config)?;
        validate_kar_selection(&config, self.kar_configured)?;
        validate_mtp_selection(&config, self.mtp_configured)?;
        self.idle()?;
        // A KAR expert archive (and overlay) is hashed whole during Load, after
        // the base shards, so it gets the same cold-load budget as KAR/MTP files.
        let timeout = load_reply_timeout(&config.inference_mode, self.kar_experts_configured);
        let _awake = self.shared.activity.hold();
        let (tx, rx) = mpsc::sync_channel(1);
        self.send(Command::Load(model, config, tx))?;
        self.wait_with_timeout(rx, timeout)
    }
    fn start_generation(
        &mut self,
        model: &LoadedModel,
        request: GenerationRequest,
    ) -> Result<GenerationStream, BackendError> {
        self.admit_generation(model, &request)?;
        let id = request.request_id.clone();
        let cancel = self.mark_active(&id)?;
        let (tx, rx) = mpsc::sync_channel(1);
        if let Err(error) = self.send(Command::Generate(model.clone(), request, cancel, tx)) {
            clear_active(&self.shared);
            return Err(error);
        }
        let result = self.wait(rx);
        if result.is_ok() {
            self.seen.insert(&id);
        } else {
            clear_active(&self.shared);
        }
        result
    }
    fn cancel(&mut self, request_id: &str) -> Result<(), BackendError> {
        let active = self.shared.active.lock().map_err(|_| unavailable("native owner state unavailable"))?;
        match active.as_ref() {
            Some(active) if active.id == request_id => {
                active.cancel.store(true, Ordering::Release);
                Ok(())
            }
            _ => Err(invalid("generation is not active")),
        }
    }
    fn reconfigure(&mut self, settings_json: &str) -> Result<String, BackendError> {
        if !self.original_serve {
            return Err(unsupported("only the Original serve path can be reconfigured at run time"));
        }
        self.idle()?;
        if !self.shared.ready.load(Ordering::Acquire) {
            return Err(unavailable("native model is not ready"));
        }
        if RECONFIGURING.swap(true, Ordering::AcqRel) {
            return Err(exhausted("a reconfiguration is already running"));
        }
        let _awake = self.shared.activity.hold();
        let (tx, rx) = mpsc::sync_channel(1);
        let result = self
            .send(Command::Reconfigure(settings_json.to_owned(), tx))
            .and_then(|()| self.wait_with_timeout(rx, RECONFIGURE_TIMEOUT));
        RECONFIGURING.store(false, Ordering::Release);
        result
    }
    fn unload(&mut self, model: LoadedModel) -> Result<(), BackendError> {
        validate_handle(&model, self.kar_expert_native_digest.as_deref())?;
        self.idle()?;
        let (tx, rx) = mpsc::sync_channel(1);
        self.send(Command::Unload(model, tx))?;
        self.wait(rx)
    }
}
impl Drop for Proxy {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        cancel_active(&self.shared);
    }
}
pub(super) struct OwnerGuard(pub(super) Arc<Shared>);
impl Drop for OwnerGuard {
    fn drop(&mut self) {
        self.0.ready.store(false, Ordering::Release);
        self.0.shutdown.store(true, Ordering::Release);
        cancel_active(&self.0);
        // The owner is gone, so is its work; the handle may live on for long.
        clear_active(&self.0);
    }
}
pub(super) struct ActiveGuard<'a>(pub(super) &'a Shared);
impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        clear_active(self.0);
    }
}
/// Work the owner thread still has for a request after its response was published
/// (`LELEKA_PREFIX_PARK_ASYNC`: the end-of-decode prefix checkpoint).
pub(super) trait DeferredTail {
    fn run_deferred_tail(&mut self);
}
impl ActiveGuard<'_> {
    /// The request is over for its client: the busy mark goes first, then the deferred tail runs. A request that
    /// arrives meanwhile passes the admission (`Proxy::idle`) and waits in the control queue, which the owner reads
    /// after the tail; it is never refused with `native generation is active`.
    pub(super) fn release_then(self, tail: &mut impl DeferredTail) {
        drop(self);
        tail.run_deferred_tail();
    }
}
pub(super) fn cancel_active(shared: &Shared) {
    if let Ok(active) = shared.active.lock()
        && let Some(active) = active.as_ref()
    {
        active.cancel.store(true, Ordering::Release);
    }
}
pub(super) fn clear_active(shared: &Shared) {
    if let Ok(mut active) = shared.active.lock() {
        *active = None;
    }
}
