//! Moved out of the parent module by STRA-338: impl api_Backend_for.

#[allow(unused_imports)]
use super::*;

impl api::Backend for GrpcBackend {
    fn identity(&self) -> api::BackendIdentity {
        api::BackendIdentity {
            name: "leleka-runtime-grpc".into(),
            implementation_version: env!("CARGO_PKG_VERSION").into(),
            api_version: api::BACKEND_API_VERSION,
        }
    }

    /// What the runtime advertises right now: re-read on every call (a health probe), empty when
    /// it is unreachable, has no model loaded, or has restarted since the attach.
    fn capabilities(&self) -> api::BackendCapabilities {
        // `capabilities` takes `&self` by contract; the probe needs a connection of its own.
        let (address, token) = (self.address, self.token.clone());
        let attached = self.attached.clone();
        let existing = self.client.clone();
        let probe = self.runtime.block_on(async move {
            let mut client = match existing {
                Some(client) => client,
                None => match RuntimeClient::connect(address, token).await {
                    Ok(client) => client,
                    Err(status) => {
                        log_status("probe_failed", &status);
                        return None;
                    }
                },
            };
            match client.snapshot().await {
                Ok(snapshot) => Some(snapshot),
                Err(status) => {
                    log_status("probe_failed", &status);
                    None
                }
            }
        });
        // the probe is one snapshot read per health tick: keep its prefix-cache summary for `prefix_cache_summary`
        if let Ok(mut cell) = self.memory_report.lock() {
            // memory pressure matters before and without a loaded model: no epoch/ready condition, only a non-empty report
            *cell = probe
                .as_ref()
                .filter(|snapshot| !snapshot.memory_json.is_empty())
                .map(|snapshot| snapshot.memory_json.clone());
        }
        if let Ok(mut cell) = self.telemetry_report.lock() {
            *cell = probe
                .as_ref()
                .filter(|snapshot| !snapshot.telemetry_json.is_empty())
                .map(|snapshot| snapshot.telemetry_json.clone());
        }
        if let Ok(mut cell) = self.prefix_summary.lock() {
            *cell = probe
                .as_ref()
                .filter(|snapshot| {
                    snapshot.model_ready
                        && !snapshot.prefix_cache_json.is_empty()
                        && attached.as_ref().is_some_and(|a| a.epoch == snapshot.epoch)
                })
                .map(|snapshot| snapshot.prefix_cache_json.clone());
        }
        match (probe, attached) {
            (Some(snapshot), Some(attached))
                if snapshot.model_ready
                    && snapshot.epoch == attached.epoch
                    && snapshot
                        .loaded
                        .as_ref()
                        .is_some_and(|l| l.handle == attached.handle) =>
            {
                snapshot
                    .capabilities
                    .as_ref()
                    .map(convert::capabilities_from_proto)
                    .unwrap_or_default()
            }
            _ => api::BackendCapabilities::default(),
        }
    }

    /// The runtime's prefix-cache summary as of the last `capabilities` probe (one health tick old at most); `None` when the
    /// runtime is unreachable, restarted since the attach, or has no such cache.
    fn prefix_cache_summary(&self) -> Option<String> {
        self.prefix_summary
            .lock()
            .ok()
            .and_then(|cell| cell.clone())
    }

    /// The runtime's memory-governor report as of the last `capabilities` probe; `None` when unreachable or it has none.
    fn memory_report(&self) -> Option<String> {
        self.memory_report.lock().ok().and_then(|cell| cell.clone())
    }

    /// The runtime's telemetry document as of the last `capabilities` probe; `None` when unreachable or it has none.
    fn telemetry_report(&self) -> Option<String> {
        self.telemetry_report
            .lock()
            .ok()
            .and_then(|cell| cell.clone())
    }

    fn load(
        &mut self,
        model: api::ModelDescriptor,
        config: api::RuntimeConfig,
    ) -> Result<api::LoadedModel, api::BackendError> {
        self.attached = None;
        let snapshot = self.snapshot()?;
        let loaded = match snapshot.loaded.as_ref().filter(|_| snapshot.model_ready) {
            Some(loaded) => convert::loaded_from_proto(loaded).map_err(|s| from_status(&s))?,
            None => {
                return Err(error(
                    api::ErrorCode::BackendUnavailable,
                    "the runtime has no model loaded; load it with leleka-cli",
                    true,
                ));
            }
        };
        loaded.validate_for_load(&model, &config).map_err(|_| {
            error(
                api::ErrorCode::UnsupportedModel,
                "the runtime's loaded model, load configuration or mode is not the one expected",
                false,
            )
        })?;
        self.attached = Some(Attached {
            epoch: snapshot.epoch,
            handle: loaded.handle.clone(),
        });
        Ok(loaded)
    }

    fn start_generation(
        &mut self,
        model: &api::LoadedModel,
        request: api::GenerationRequest,
    ) -> Result<api::GenerationStream, api::BackendError> {
        let attached = self.attached.clone().ok_or_else(|| {
            error(
                api::ErrorCode::BackendUnavailable,
                "not attached to a loaded model",
                true,
            )
        })?;
        if attached.handle != model.handle {
            return Err(error(
                api::ErrorCode::BackendUnavailable,
                "stale model handle",
                true,
            ));
        }
        // Fresh identity check: the runtime may have restarted since the last call.
        let snapshot = match self.snapshot() {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.attached = None;
                return Err(error);
            }
        };
        let still = snapshot
            .loaded
            .as_ref()
            .is_some_and(|l| l.handle == attached.handle);
        if snapshot.epoch != attached.epoch || !snapshot.model_ready || !still {
            self.attached = None;
            return Err(error(
                api::ErrorCode::BackendUnavailable,
                "the runtime restarted or unloaded the model",
                true,
            ));
        }
        let mut wire = proto::GenerateRequest {
            request_id: request.request_id.clone(),
            expected_epoch: attached.epoch.clone(),
            handle: attached.handle.clone(),
            ..Default::default()
        };
        convert::apply_generation_request(&mut wire, &request);
        let client = self.client.as_mut().expect("snapshot connected the client");
        let generation = self
            .runtime
            .block_on(client.generate(wire))
            .map_err(|status| {
                log_status("generate_failed", &status);
                from_status(&status)
            })?;
        *self.active.lock().expect("active lock") = Some(ActiveRequest {
            id: request.request_id,
            epoch: attached.epoch,
        });
        let (sink, stream) = api::GenerationSink::channel();
        let active = Arc::clone(&self.active);
        self.runtime.spawn(pump(generation, sink, active));
        Ok(stream)
    }

    fn cancel(&mut self, request_id: &str) -> Result<(), api::BackendError> {
        let active = self.active.lock().expect("active lock").clone();
        let Some(active) = active.filter(|a| a.id == request_id) else {
            return Err(error(
                api::ErrorCode::InvalidRequest,
                "generation is not active",
                false,
            ));
        };
        let Some(client) = self.client.as_mut() else {
            return Err(error(
                api::ErrorCode::BackendUnavailable,
                "not connected",
                true,
            ));
        };
        self.runtime
            .block_on(client.cancel(proto::CancelRequest {
                request_id: active.id,
                expected_epoch: active.epoch,
            }))
            .map(|_| ())
            .map_err(|status| from_status(&status))
    }

    fn reconfigure(&mut self, settings_json: &str) -> Result<String, api::BackendError> {
        let Some(attached) = self.attached.clone() else {
            return Err(error(
                api::ErrorCode::BackendUnavailable,
                "no model is attached",
                true,
            ));
        };
        let Some(client) = self.client.as_mut() else {
            return Err(error(
                api::ErrorCode::BackendUnavailable,
                "not connected",
                true,
            ));
        };
        let reply = self
            .runtime
            .block_on(client.reconfigure(proto::ReconfigureRequest {
                operation_id: String::new(),
                expected_epoch: attached.epoch,
                settings_json: settings_json.to_owned(),
            }))
            .map_err(|status| from_status(&status))?;
        if reply.ok {
            return Ok(reply.effective_json);
        }
        let code = match reply.error_code.as_str() {
            "invalid" => api::ErrorCode::InvalidRequest,
            "unsupported" => api::ErrorCode::UnsupportedModel,
            "exhausted" => api::ErrorCode::ResourceExhausted,
            "unavailable" => api::ErrorCode::BackendUnavailable,
            _ => api::ErrorCode::Internal,
        };
        Err(api::BackendError {
            code,
            message: reply.error,
            retryable: reply.retryable,
        })
    }

    fn unload(&mut self, _: api::LoadedModel) -> Result<(), api::BackendError> {
        Err(error(
            api::ErrorCode::InvalidRequest,
            "this backend only attaches to a loaded runtime; unload it with leleka-cli",
            false,
        ))
    }
}
