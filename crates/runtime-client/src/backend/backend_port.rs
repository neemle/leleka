//! The `Backend` contract served by the gRPC adapter: identity, capabilities and reports re-read from the runtime,
//! attaching to the loaded model (no load or unload RPC), starting a generation, cancel and `reconfigure`.

use super::{ActiveRequest, Arc, Attached, GrpcBackend, api, convert, error, from_status, probe, proto, pump};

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
        let probe = self.probe_snapshot();
        self.keep_reports(probe.as_ref());
        probe::advertised(probe, self.attached.clone())
    }
    /// The runtime's prefix-cache summary as of the last `capabilities` probe (one health tick old at most); `None`
    /// when the runtime is unreachable, restarted since the attach, or has no such cache.
    fn prefix_cache_summary(&self) -> Option<String> {
        self.prefix_summary
            .lock()
            .ok()
            .and_then(|cell| cell.clone())
    }

    /// The runtime's memory-governor report as of the last `capabilities` probe; `None` when unreachable or it has
    /// none.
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
        let attached = self.attached_to(model)?;
        self.detach_if_unattached(&attached)?;
        let mut wire = proto::GenerateRequest {
            request_id: request.request_id.clone(),
            expected_epoch: attached.epoch.clone(),
            handle: attached.handle.clone(),
            ..Default::default()
        };
        convert::apply_generation_request(&mut wire, &request);
        let generation = self.dispatch(wire)?;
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
        let reply = self.send_reconfigure(attached.epoch, settings_json)?;
        if reply.ok {
            return Ok(reply.effective_json);
        }
        Err(api::BackendError {
            code: probe::reconfigure_error_code(&reply.error_code),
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
