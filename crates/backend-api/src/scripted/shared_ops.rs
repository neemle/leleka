//! The state transitions of the scripted engine's shared state: what `load` and `start_generation`
//! record, validate and claim, one action per function.

use super::{
    ActiveGeneration, Arc, AtomicBool, BackendError, ErrorCode, GenerationRequest, LoadedModel, ModelDescriptor,
    Ordering, RuntimeConfig, Script, Shared, Step, error, handle_name,
};

impl Shared {
    /// Remembers a load request before it is validated (the test sees refused loads too).
    pub(super) fn record_load(&self, model: &ModelDescriptor, config: &RuntimeConfig) {
        self.loads
            .lock()
            .unwrap()
            .push((model.clone(), config.clone()));
    }

    /// Refuses a load: invalid configuration first, then an engine that is down, then another model.
    pub(super) fn validate_load(
        &self,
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
        if self.down.load(Ordering::Acquire) {
            return Err(error(ErrorCode::BackendUnavailable, "engine is down", true));
        }
        if model != &self.descriptor {
            return Err(error(
                ErrorCode::UnsupportedModel,
                "unsupported model",
                false,
            ));
        }
        Ok(())
    }

    /// Marks the engine loaded under a new epoch and returns the loaded model of that epoch.
    pub(super) fn activate(&self, model: ModelDescriptor, config: RuntimeConfig) -> LoadedModel {
        self.kill.store(false, Ordering::Release);
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.ready.store(true, Ordering::Release);
        LoadedModel {
            handle: handle_name(epoch),
            descriptor: model,
            load_config_version: config.load_config_version,
            effective_mode: config.inference_mode,
            mode_identity_digest: format!("sha256:{}", "d".repeat(64)),
        }
    }

    /// Refuses a generation: the model is not loaded, the handle is stale, or the request is invalid.
    pub(super) fn validate_start(
        &self,
        model: &LoadedModel,
        request: &GenerationRequest,
    ) -> Result<(), BackendError> {
        if !self.ready.load(Ordering::Acquire) {
            return Err(error(
                ErrorCode::BackendUnavailable,
                "model is not loaded",
                true,
            ));
        }
        if model.handle != handle_name(self.epoch.load(Ordering::Acquire)) {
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

    /// Takes the single generation slot for `id` and returns its cancel flag.
    pub(super) fn claim_active(&self, id: &str) -> Result<Arc<AtomicBool>, BackendError> {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut active = self.active.lock().unwrap();
        if active.is_some() {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "a generation is already running",
                true,
            ));
        }
        *active = Some(ActiveGeneration {
            id: id.to_owned(),
            cancel: cancel.clone(),
        });
        Ok(cancel)
    }

    /// The script of the generation: the responder's if one is installed, else the FIFO's head.
    pub(super) fn next_script(&self, request: &GenerationRequest) -> Script {
        let mut responder = self.responder.lock().unwrap();
        match responder.as_mut() {
            Some(responder) => responder(request),
            None => self
                .queue
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(no_script_queued),
        }
    }
}

/// The script played when nothing was queued: the generation fails.
fn no_script_queued() -> Script {
    Script::new(vec![Step::Fail {
        code: ErrorCode::Internal,
        message: "no script queued".into(),
        retryable: false,
    }])
}
