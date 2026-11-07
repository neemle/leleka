//! Moved out of the parent module by STRA-338: impl Backend_for_ScriptedEngine.

#[allow(unused_imports)]
use super::*;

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

    /// Accepts any document that looks like a JSON object unless it names a member `"bad"` (refused
    /// as an invalid request) and echoes it.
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
        self.shared.record_load(&model, &config);
        self.shared.validate_load(&model, &config)?;
        Ok(self.shared.activate(model, config))
    }

    fn start_generation(
        &mut self,
        model: &LoadedModel,
        request: GenerationRequest,
    ) -> Result<GenerationStream, BackendError> {
        let shared = &self.shared;
        shared.validate_start(model, &request)?;
        let cancel = shared.claim_active(&request.request_id)?;
        shared.requests.lock().unwrap().push(request.clone());
        let script = shared.next_script(&request);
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
