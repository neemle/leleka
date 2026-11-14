//! The generation RPC.

use super::{
    AcceptanceGuard, EVENT_QUEUE, GenerationResponse, MESSAGE_LIMIT, ReceiverStream, Request, Response, RuntimeServer,
    State, Status, WireStream, api, backend_status, close_admission, fence, loaded_with_handle, lock, mpsc, proto,
    proves_nonacceptance, publish, pump, refusal, uuid,
};

/// The request is within the documented ranges; returns the backend sampling controls.
fn check_generation(command: &proto::GenerateRequest) -> Result<api::SamplingOptions, Status> {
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
    crate::runtime_sampling::to_backend(command).map_err(|()| {
        refusal(
            tonic::Code::InvalidArgument,
            "unsupported_generation_request",
        )
    })
}

/// No generation can start: one is in flight, a lifecycle operation runs, the server stops or the sequence ends.
fn generation_full(state: &State) -> bool {
    state.active.is_some() || state.lifecycle_busy || state.stopping || state.sequence == u64::MAX
}

/// The backend request for `command`; the prompt moves out of the command.
fn backend_request(
    command: &mut proto::GenerateRequest,
    sampling: api::SamplingOptions,
) -> api::GenerationRequest {
    api::GenerationRequest {
        request_id: command.request_id.clone(),
        prompt: std::mem::take(&mut command.prompt),
        max_output_tokens: command.max_output_tokens,
        temperature_milli: command.temperature_milli,
        sampling,
    }
}

/// Whether the request may take the generation slot; returns the model it would run on.
fn admit_generation(
    state: &State,
    command: &proto::GenerateRequest,
) -> Result<api::LoadedModel, Status> {
    fence(state, &command.expected_epoch)?;
    if state.requests.contains(&command.request_id) {
        // An old ID may have accepted/visible effects. Its rejection
        // cannot authorize a retry of that identity on another member,
        // including when this member's registry or slot is full.
        return Err(Status::already_exists("generation_not_replayed"));
    }
    if generation_full(state) {
        return Err(refusal(
            tonic::Code::ResourceExhausted,
            "generation_capacity",
        ));
    }
    let loaded = loaded_with_handle(state, &command.handle)?;
    if !state.capabilities.supports(&loaded.descriptor) {
        return Err(refusal(tonic::Code::FailedPrecondition, "model_not_ready"));
    }
    Ok(loaded)
}

impl RuntimeServer {
    pub(super) async fn handle_generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<WireStream<proto::GenerationFrame>>, Status> {
        let _permit = self.authorize(&request, MESSAGE_LIMIT)?;
        let mut command = request.into_inner();
        uuid(&command.request_id)?;
        let sampling = check_generation(&command)?;
        let loaded = self.reserve_generation(&command)?;
        let backend_request = backend_request(&mut command, sampling);
        let mut acceptance_guard = AcceptanceGuard {
            inner: self.inner.clone(),
            id: command.request_id.clone(),
            armed: true,
        };
        let stream = self
            .start_backend(loaded, backend_request, &mut acceptance_guard)
            .await?;
        Ok(self.stream_response(
            command.request_id,
            command.expected_epoch,
            stream,
            &mut acceptance_guard,
        ))
    }

    /// Takes the generation slot for the request and returns the model it runs on.
    fn reserve_generation(
        &self,
        command: &proto::GenerateRequest,
    ) -> Result<api::LoadedModel, Status> {
        let mut state = lock(&self.inner.state)?;
        let loaded = admit_generation(&state, command)?;
        state.requests.insert(&command.request_id);
        state.active = Some(command.request_id.clone());
        publish(&self.inner, &mut state);
        Ok(loaded)
    }

    /// Starts the generation in the backend; a rejection settles the reservation before it is returned.
    async fn start_backend(
        &self,
        loaded: api::LoadedModel,
        backend_request: api::GenerationRequest,
        guard: &mut AcceptanceGuard,
    ) -> Result<api::GenerationStream, Status> {
        let inner = self.inner.clone();
        let id = backend_request.request_id.clone();
        let started = tokio::task::spawn_blocking(move || {
            lock(&inner.backend)?
                .start_generation(&loaded, backend_request)
                .map_err(|e| backend_status(&e))
        })
        .await;
        match started {
            Ok(Ok(stream)) => Ok(stream),
            other => {
                let status = match other {
                    Ok(Err(status)) => status,
                    _ => Status::internal("generation_acceptance_uncertain"),
                };
                if proves_nonacceptance(&status) {
                    self.release_reservation(&id, guard)?;
                } else {
                    close_admission(&self.inner);
                }
                Err(status)
            }
        }
    }

    /// Releases the reservation of a request proved not to have been accepted.
    fn release_reservation(&self, id: &str, guard: &mut AcceptanceGuard) -> Result<(), Status> {
        guard.armed = false;
        // This reservation is proved to have produced no accepted
        // effects. Release only it, so the daemon's bounded retry
        // may reuse the same identity. Uncertain/accepted IDs stay.
        let mut state = lock(&self.inner.state)?;
        state.requests.remove(id);
        if state.active.as_deref() == Some(id) {
            state.active = None;
        }
        publish(&self.inner, &mut state);
        Ok(())
    }

    /// Hands the accepted stream to the pump and wraps its receiver as the response.
    fn stream_response(
        &self,
        id: String,
        epoch: String,
        stream: api::GenerationStream,
        guard: &mut AcceptanceGuard,
    ) -> Response<WireStream<proto::GenerationFrame>> {
        let (sender, receiver) = mpsc::channel(EVENT_QUEUE);
        let inner = self.inner.clone();
        let pumped_id = id.clone();
        tokio::task::spawn_blocking(move || pump(inner, pumped_id, epoch, stream, sender));
        guard.armed = false;
        let guarded = GenerationResponse {
            receiver: ReceiverStream::new(receiver),
            inner: self.inner.clone(),
            id,
            terminal: false,
        };
        let mut response = Response::new(Box::pin(guarded) as WireStream<proto::GenerationFrame>);
        response.metadata_mut().insert(
            "x-leleka-accepted",
            "true".parse().expect("literal metadata"),
        );
        response
    }
}
