//! The `Backend` contract served by the scripted engine: identity and capabilities, load and unload, `reconfigure`,
//! starting a generation (refusals first, then the one generation slot, then the script that is played) and cancel.

use super::{
    ActiveGeneration, Arc, AtomicBool, Backend, BackendCapabilities, BackendError, BackendIdentity, ErrorCode,
    GenerationRequest, GenerationSink, GenerationStream, LoadedModel, ModelDescriptor, Ordering, RuntimeConfig, Script,
    ScriptedEngine, Shared, Step, SupportedModelTuple, error, handle_name, play, thread,
};

impl Backend for ScriptedEngine {
    fn identity(&self) -> BackendIdentity {
        BackendIdentity {
            name: "scripted".into(),
            implementation_version: "test".into(),
            api_version: crate::BACKEND_API_VERSION,
        }
    }

    fn prefix_cache_summary(&self) -> Option<String> {
        self.shared.prefix_summary.lock().unwrap().clone()
    }

    fn memory_report(&self) -> Option<String> {
        self.shared.memory_report.lock().unwrap().clone()
    }

    /// Accepts any document that looks like a JSON object unless it names a member `"bad"` (refused as an invalid
    /// request) and echoes it.
    fn reconfigure(&mut self, settings_json: &str) -> Result<String, BackendError> {
        let invalid = |message: &str| BackendError {
            code: ErrorCode::InvalidRequest,
            message: message.into(),
            retryable: false,
        };
        let trimmed = settings_json.trim();
        if !(trimmed.starts_with('{') && trimmed.ends_with('}')) {
            return Err(invalid("not an object"));
        }
        if trimmed.contains("\"bad\"") {
            return Err(invalid("bad setting"));
        }
        self.shared
            .settings
            .lock()
            .unwrap()
            .push(trimmed.to_owned());
        Ok(trimmed.to_owned())
    }

    fn capabilities(&self) -> BackendCapabilities {
        let d = &self.shared.descriptor;
        BackendCapabilities {
            supported_models: if self.shared.ready.load(Ordering::Acquire) {
                vec![SupportedModelTuple {
                    family: d.family.clone(),
                    architecture: d.architecture.clone(),
                    weight_format: d.weight_format.clone(),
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
        model: ModelDescriptor,
        config: RuntimeConfig,
    ) -> Result<LoadedModel, BackendError> {
        self.shared
            .loads
            .lock()
            .unwrap()
            .push((model.clone(), config.clone()));
        check_loadable(&self.shared, &model, &config)?;
        self.shared.kill.store(false, Ordering::Release);
        let epoch = self.shared.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.shared.ready.store(true, Ordering::Release);
        Ok(LoadedModel {
            handle: handle_name(epoch),
            descriptor: model,
            load_config_version: config.load_config_version,
            effective_mode: config.inference_mode,
            mode_identity_digest: format!("sha256:{}", "d".repeat(64)),
        })
    }

    fn start_generation(
        &mut self,
        model: &LoadedModel,
        request: GenerationRequest,
    ) -> Result<GenerationStream, BackendError> {
        let shared = &self.shared;
        admit(shared, model, &request)?;
        let cancel = Arc::new(AtomicBool::new(false));
        claim_slot(shared, &request, &cancel)?;
        shared.requests.lock().unwrap().push(request.clone());
        let script = next_script(shared, &request);
        let (sink, stream) = GenerationSink::channel();
        let shared = Arc::clone(&self.shared);
        thread::spawn(move || play(&shared, &cancel, sink, script));
        Ok(stream)
    }

    fn cancel(&mut self, request_id: &str) -> Result<(), BackendError> {
        self.shared
            .cancels
            .lock()
            .unwrap()
            .push(request_id.to_owned());
        match self.shared.active.lock().unwrap().as_ref() {
            Some(active) if active.id == request_id => {
                active.cancel.store(true, Ordering::Release);
                Ok(())
            }
            _ => Err(error(
                ErrorCode::InvalidRequest,
                "generation is not active",
                false,
            )),
        }
    }

    fn unload(&mut self, model: LoadedModel) -> Result<(), BackendError> {
        if model.handle != handle_name(self.shared.epoch.load(Ordering::Acquire)) {
            return Err(error(
                ErrorCode::InvalidRequest,
                "stale model handle",
                false,
            ));
        }
        self.shared.ready.store(false, Ordering::Release);
        Ok(())
    }
}

/// The refusals of a load, in order: invalid configuration, engine down, unsupported model.
fn check_loadable(
    shared: &Shared,
    model: &ModelDescriptor,
    config: &RuntimeConfig,
) -> Result<(), BackendError> {
    config.validate().map_err(|_| {
        error(
            ErrorCode::InvalidRequest,
            "invalid load configuration",
            false,
        )
    })?;
    if shared.down.load(Ordering::Acquire) {
        return Err(error(ErrorCode::BackendUnavailable, "engine is down", true));
    }
    if model != &shared.descriptor {
        return Err(error(
            ErrorCode::UnsupportedModel,
            "unsupported model",
            false,
        ));
    }
    Ok(())
}

/// The refusals of a generation before it takes the slot: not loaded, stale handle, invalid request.
fn admit(
    shared: &Shared,
    model: &LoadedModel,
    request: &GenerationRequest,
) -> Result<(), BackendError> {
    if !shared.ready.load(Ordering::Acquire) {
        return Err(error(
            ErrorCode::BackendUnavailable,
            "model is not loaded",
            true,
        ));
    }
    if model.handle != handle_name(shared.epoch.load(Ordering::Acquire)) {
        return Err(error(
            ErrorCode::BackendUnavailable,
            "stale model handle",
            true,
        ));
    }
    if request.request_id.is_empty() || request.max_output_tokens == 0 {
        return Err(error(ErrorCode::InvalidRequest, "invalid request", false));
    }
    Ok(())
}

/// Takes the one generation slot for `request`, or refuses when a generation is already running.
fn claim_slot(
    shared: &Shared,
    request: &GenerationRequest,
    cancel: &Arc<AtomicBool>,
) -> Result<(), BackendError> {
    let mut active = shared.active.lock().unwrap();
    if active.is_some() {
        return Err(error(
            ErrorCode::ResourceExhausted,
            "a generation is already running",
            true,
        ));
    }
    *active = Some(ActiveGeneration {
        id: request.request_id.clone(),
        cancel: cancel.clone(),
    });
    Ok(())
}

/// The script of `request`: the responder's, else the next queued one, else a failure.
fn next_script(shared: &Shared, request: &GenerationRequest) -> Script {
    let mut responder = shared.responder.lock().unwrap();
    match responder.as_mut() {
        Some(responder) => responder(request),
        None => shared.queue.lock().unwrap().pop_front().unwrap_or_else(|| {
            Script::new(vec![Step::Fail {
                code: ErrorCode::Internal,
                message: "no script queued".into(),
                retryable: false,
            }])
        }),
    }
}
