//! The generation RPC.

use super::*;

impl RuntimeServer {
    pub(super) async fn handle_generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<WireStream<proto::GenerationFrame>>, Status> {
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
        let mut response = Response::new(Box::pin(guarded) as WireStream<proto::GenerationFrame>);
        response.metadata_mut().insert(
            "x-leleka-accepted",
            "true".parse().expect("literal metadata"),
        );
        Ok(response)
    }
}
