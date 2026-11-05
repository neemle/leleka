//! Moved out of the parent module by STRA-338: impl proto_runtime_server_Runtime.

#[allow(unused_imports)]
use super::*;

#[tonic::async_trait]
impl proto::runtime_server::Runtime for RuntimeServer {
    async fn handshake(
        &self,
        request: Request<proto::Hello>,
    ) -> Result<Response<proto::Snapshot>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let hello = request.into_inner();
        if hello.protocol_version != PROTOCOL_VERSION
            || hello.backend_api_version != u32::from(api::BACKEND_API_VERSION)
        {
            return Err(refusal(
                tonic::Code::FailedPrecondition,
                "protocol_version_mismatch",
            ));
        }
        Ok(Response::new(current_snapshot(&self.inner)?))
    }
    async fn snapshot(
        &self,
        request: Request<proto::Empty>,
    ) -> Result<Response<proto::Snapshot>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        Ok(Response::new(current_snapshot(&self.inner)?))
    }
    type WatchStream = WireStream<proto::Snapshot>;
    async fn watch(
        &self,
        request: Request<proto::Cursor>,
    ) -> Result<Response<Self::WatchStream>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let watch_permit = self
            .inner
            .watchers
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("watch_capacity"))?;
        let mut changes = self.inner.changes.subscribe();
        let first = current_snapshot(&self.inner)?;
        let inner = self.inner.clone();
        // Every notification is a full bounded observation, including cursor
        // gaps/replacement epochs. It never starts or replays inference.
        let stream = async_stream::try_stream! {
            let _watch_permit = watch_permit;
            let stopped = !first.transport_ready;
            yield first;
            if stopped { return; }
            loop {
                match changes.recv().await {
                    Ok(next) => {
                        let stopped = !next.transport_ready;
                        yield next;
                        if stopped { break; }
                    },
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let next = current_snapshot(&inner)?;
                        yield next;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }
    async fn load(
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
    async fn unload(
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
    async fn operation(
        &self,
        request: Request<proto::OperationQuery>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let query = request.into_inner();
        uuid(&query.operation_id)?;
        let state = lock(&self.inner.state)?;
        if query.expected_epoch != state.epoch
            || !state.operations.contains_key(&query.operation_id)
        {
            return Ok(Response::new(proto::OperationResult {
                operation_id: query.operation_id,
                epoch: state.epoch.clone(),
                state: proto::operation_result::State::Indeterminate as i32,
                reason: "unknown_operation".into(),
                loaded: None,
            }));
        }
        Ok(Response::new(
            state.operations[&query.operation_id].result.clone(),
        ))
    }
    type GenerateStream = WireStream<proto::GenerationFrame>;
    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let _permit = self.authorize(&request, MESSAGE_LIMIT)?;
        let command = request.into_inner();
        uuid(&command.request_id)?;
        if command.prompt.len() > 1024 * 1024
            || command.max_output_tokens == 0
            || command.max_output_tokens > api::MAX_OUTPUT_TOKENS
        {
            return Err(refusal(
                tonic::Code::InvalidArgument,
                "unsupported_generation_request",
            ));
        }
        // Sampling is served by the backend (Original sampler chain); the Original's documented
        // ranges are enforced here too, so an out-of-contract request never reaches a worker.
        let sampling = crate::runtime_sampling::to_backend(&command).map_err(|()| {
            refusal(
                tonic::Code::InvalidArgument,
                "unsupported_generation_request",
            )
        })?;
        let loaded = {
            let mut state = lock(&self.inner.state)?;
            fence(&state, &command.expected_epoch)?;
            if state.requests.contains(&command.request_id) {
                // An old ID may have accepted/visible effects. Its rejection
                // cannot authorize a retry of that identity on another member,
                // including when this member's registry or slot is full.
                return Err(Status::already_exists("generation_not_replayed"));
            }
            if state.active.is_some()
                || state.lifecycle_busy
                || state.stopping
                || state.sequence == u64::MAX
            {
                return Err(refusal(
                    tonic::Code::ResourceExhausted,
                    "generation_capacity",
                ));
            }
            let loaded = state
                .loaded
                .as_ref()
                .filter(|m| m.handle == command.handle)
                .cloned()
                .ok_or_else(|| refusal(tonic::Code::FailedPrecondition, "stale_model_handle"))?;
            if !state.capabilities.supports(&loaded.descriptor) {
                return Err(refusal(tonic::Code::FailedPrecondition, "model_not_ready"));
            }
            state.requests.insert(&command.request_id);
            state.active = Some(command.request_id.clone());
            publish(&self.inner, &mut state);
            loaded
        };
        let inner = self.inner.clone();
        let backend_request = api::GenerationRequest {
            request_id: command.request_id.clone(),
            prompt: command.prompt,
            max_output_tokens: command.max_output_tokens,
            temperature_milli: command.temperature_milli,
            sampling,
        };
        let mut acceptance_guard = AcceptanceGuard {
            inner: self.inner.clone(),
            id: command.request_id.clone(),
            armed: true,
        };
        let started = tokio::task::spawn_blocking(move || {
            lock(&inner.backend)?
                .start_generation(&loaded, backend_request)
                .map_err(|e| backend_status(&e))
        })
        .await;
        let stream = match started {
            Ok(Ok(stream)) => stream,
            other => {
                let status = match other {
                    Ok(Err(status)) => status,
                    _ => Status::internal("generation_acceptance_uncertain"),
                };
                if status
                    .metadata()
                    .get("x-leleka-accepted")
                    .and_then(|v| v.to_str().ok())
                    == Some("false")
                {
                    acceptance_guard.armed = false;
                    // This reservation is proved to have produced no accepted
                    // effects. Release only it, so the daemon's bounded retry
                    // may reuse the same identity. Uncertain/accepted IDs stay.
                    let mut state = lock(&self.inner.state)?;
                    state.requests.remove(&command.request_id);
                    if state.active.as_deref() == Some(&command.request_id) {
                        state.active = None;
                    }
                    publish(&self.inner, &mut state);
                } else {
                    close_admission(&self.inner);
                }
                return Err(status);
            }
        };
        let (sender, receiver) = mpsc::channel(EVENT_QUEUE);
        let inner = self.inner.clone();
        let id = command.request_id.clone();
        let epoch = command.expected_epoch.clone();
        tokio::task::spawn_blocking(move || pump(inner, id, epoch, stream, sender));
        acceptance_guard.armed = false;
        let guarded = GenerationResponse {
            receiver: ReceiverStream::new(receiver),
            inner: self.inner.clone(),
            id: command.request_id,
            terminal: false,
        };
        let mut response = Response::new(Box::pin(guarded) as Self::GenerateStream);
        response.metadata_mut().insert(
            "x-leleka-accepted",
            "true".parse().expect("literal metadata"),
        );
        Ok(response)
    }
    async fn reconfigure(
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
    async fn cancel(
        &self,
        request: Request<proto::CancelRequest>,
    ) -> Result<Response<proto::CancelAck>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        uuid(&command.request_id)?;
        {
            let state = lock(&self.inner.state)?;
            fence(&state, &command.expected_epoch)?;
            if !state.requests.contains(&command.request_id) {
                return Err(refusal(tonic::Code::NotFound, "unknown_request"));
            }
            if state.active.as_deref() != Some(&command.request_id) {
                return Ok(Response::new(proto::CancelAck {
                    request_id: command.request_id,
                    epoch: command.expected_epoch,
                    acknowledged: true,
                }));
            }
        }
        let inner = self.inner.clone();
        let id = command.request_id.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            let cancelled = lock(&inner.backend)?
                .cancel(&id)
                .map_err(|_| Status::internal("cancel_uncertain"));
            // The request may have reached its terminal between the active
            // check and the backend call; a finished request is already
            // cancelled as far as the caller can observe.
            if cancelled.is_err() && lock(&inner.state)?.active.as_deref() != Some(id.as_str()) {
                return Ok(());
            }
            cancelled
        })
        .await
        .map_err(|_| Status::internal("cancel_uncertain"))?;
        outcome?;
        Ok(Response::new(proto::CancelAck {
            request_id: command.request_id,
            epoch: command.expected_epoch,
            acknowledged: true,
        }))
    }
}
