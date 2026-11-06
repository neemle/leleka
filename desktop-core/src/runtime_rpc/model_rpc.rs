//! The model RPCs: load, unload and reconfigure.

use super::*;

impl RuntimeServer {
    pub(super) async fn handle_load(
        &self,
        request: Request<proto::LoadRequest>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        let model = descriptor_from_proto(
            command
                .model
                .as_ref()
                .ok_or_else(|| refusal(tonic::Code::InvalidArgument, "missing_model"))?,
        )?;
        let config = config_from_proto(
            command
                .config
                .as_ref()
                .ok_or_else(|| refusal(tonic::Code::InvalidArgument, "missing_config"))?,
        )?;
        let mut canonical = command.clone();
        canonical.operation_id.clear();
        let digest = operation_digest(b"load\0", &canonical);
        let (accepted, execute) =
            self.reserve(&command.operation_id, &command.expected_epoch, digest)?;
        if execute {
            let inner = self.inner.clone();
            tokio::task::spawn_blocking(move || {
                let mut guard = LifecycleGuard {
                    inner: inner.clone(),
                    operation_id: command.operation_id.clone(),
                    armed: true,
                };
                let result = (|| {
                    let mut backend = lock(&inner.backend)?;
                    let loaded = backend
                        .load(model.clone(), config.clone())
                        .map_err(|e| backend_status(&e))?;
                    loaded
                        .validate_for_load(&model, &config)
                        .map_err(|_| Status::internal("invalid_backend_load_result"))?;
                    Ok::<_, Status>((loaded, backend.capabilities()))
                })();
                if let Ok(mut state) = inner.state.lock() {
                    let (phase, reason, loaded) = match result {
                        Ok((loaded, capabilities)) => {
                            state.loaded = Some(loaded.clone());
                            state.capabilities = capabilities;
                            (
                                proto::operation_result::State::Completed,
                                "completed",
                                Some(loaded_to_proto(&loaded)),
                            )
                        }
                        Err(status)
                            if status
                                .metadata()
                                .get("x-leleka-accepted")
                                .and_then(|v| v.to_str().ok())
                                == Some("false") =>
                        {
                            (proto::operation_result::State::Failed, "load_failed", None)
                        }
                        Err(_) => {
                            state.loaded = None;
                            state.capabilities = api::BackendCapabilities::default();
                            (
                                proto::operation_result::State::Indeterminate,
                                "load_uncertain",
                                None,
                            )
                        }
                    };
                    if let Some(operation) = state.operations.get_mut(&command.operation_id) {
                        operation.result.state = phase as i32;
                        operation.result.reason = reason.into();
                        operation.result.loaded = loaded;
                    }
                    state.lifecycle_busy = false;
                    guard.armed = false;
                    publish(&inner, &mut state);
                }
            });
        }
        Ok(Response::new(accepted))
    }
    pub(super) async fn handle_unload(
        &self,
        request: Request<proto::UnloadRequest>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        let mut canonical = command.clone();
        canonical.operation_id.clear();
        let digest = operation_digest(b"unload\0", &canonical);
        let loaded = {
            let state = lock(&self.inner.state)?;
            fence(&state, &command.expected_epoch)?;
            // Completed duplicates are resolved even when the model was unloaded.
            if let Some(old) = state.operations.get(&command.operation_id) {
                if old.digest != digest {
                    return Err(refusal(tonic::Code::AlreadyExists, "operation_conflict"));
                }
                return Ok(Response::new(old.result.clone()));
            }
            state
                .loaded
                .as_ref()
                .filter(|m| m.handle == command.handle)
                .cloned()
                .ok_or_else(|| refusal(tonic::Code::FailedPrecondition, "stale_model_handle"))?
        };
        let (accepted, execute) =
            self.reserve(&command.operation_id, &command.expected_epoch, digest)?;
        if execute {
            let inner = self.inner.clone();
            tokio::task::spawn_blocking(move || {
                let mut guard = LifecycleGuard {
                    inner: inner.clone(),
                    operation_id: command.operation_id.clone(),
                    armed: true,
                };
                let result = lock(&inner.backend)
                    .and_then(|mut b| b.unload(loaded).map_err(|e| backend_status(&e)));
                if let Ok(mut state) = inner.state.lock() {
                    // Failed/uncertain unload also closes model admission.
                    state.loaded = None;
                    state.capabilities = api::BackendCapabilities::default();
                    if let Some(operation) = state.operations.get_mut(&command.operation_id) {
                        operation.result.state = if result.is_ok() {
                            proto::operation_result::State::Completed
                        } else {
                            proto::operation_result::State::Indeterminate
                        } as i32;
                        operation.result.reason = if result.is_ok() {
                            "completed"
                        } else {
                            "unload_uncertain"
                        }
                        .into();
                    }
                    state.lifecycle_busy = false;
                    guard.armed = false;
                    publish(&inner, &mut state);
                }
            });
        }
        Ok(Response::new(accepted))
    }
    pub(super) async fn handle_reconfigure(
        &self,
        request: Request<proto::ReconfigureRequest>,
    ) -> Result<Response<proto::ReconfigureReply>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        if command.settings_json.is_empty() || command.settings_json.len() > 4096 {
            return Err(refusal(tonic::Code::InvalidArgument, "settings_size"));
        }
        {
            let state = lock(&self.inner.state)?;
            fence(&state, &command.expected_epoch)?;
            if state.loaded.is_none() {
                return Err(refusal(tonic::Code::FailedPrecondition, "no_model_loaded"));
            }
            if state.active.is_some() || state.lifecycle_busy {
                return Err(refusal(tonic::Code::FailedPrecondition, "runtime_busy"));
            }
        }
        let inner = self.inner.clone();
        let settings = command.settings_json.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            let mut backend = lock(&inner.backend)?;
            Ok::<_, Status>(backend.reconfigure(&settings))
        })
        .await
        .map_err(|_| Status::internal("reconfigure_uncertain"))??;
        let reply = match outcome {
            Ok(effective) => proto::ReconfigureReply {
                operation_id: command.operation_id,
                epoch: command.expected_epoch,
                ok: true,
                effective_json: effective,
                ..Default::default()
            },
            Err(error) => proto::ReconfigureReply {
                operation_id: command.operation_id,
                epoch: command.expected_epoch,
                ok: false,
                error_code: match error.code {
                    api::ErrorCode::InvalidRequest => "invalid",
                    api::ErrorCode::UnsupportedModel => "unsupported",
                    api::ErrorCode::ResourceExhausted => "exhausted",
                    api::ErrorCode::BackendUnavailable => "unavailable",
                    api::ErrorCode::Internal => "internal",
                }
                .to_owned(),
                error: error.message,
                retryable: error.retryable,
                ..Default::default()
            },
        };
        Ok(Response::new(reply))
    }
}
