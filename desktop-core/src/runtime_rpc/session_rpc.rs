//! The session RPCs: handshake, snapshot, watch, operation lookup and cancel.

use super::{
    Arc, FRAME_LIMIT, Inner, OwnedSemaphorePermit, PROTOCOL_VERSION, Request, Response, RuntimeServer, Status, Stream,
    WireStream, api, broadcast, current_snapshot, fence, lock, proto, refusal, uuid,
};

/// The acknowledgement of a cancel: the request is cancelled, or was already finished.
fn cancel_ack(command: proto::CancelRequest) -> Response<proto::CancelAck> {
    Response::new(proto::CancelAck {
        request_id: command.request_id,
        epoch: command.expected_epoch,
        acknowledged: true,
    })
}

/// Every notification is a full bounded observation, including cursor gaps/replacement epochs.
/// It never starts or replays inference.
fn watch_stream(
    watch_permit: OwnedSemaphorePermit,
    mut changes: broadcast::Receiver<proto::Snapshot>,
    first: proto::Snapshot,
    inner: Arc<Inner>,
) -> impl Stream<Item = Result<proto::Snapshot, Status>> {
    async_stream::try_stream! {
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
    }
}

impl RuntimeServer {
    pub(super) async fn handle_handshake(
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
    pub(super) async fn handle_snapshot(
        &self,
        request: Request<proto::Empty>,
    ) -> Result<Response<proto::Snapshot>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        Ok(Response::new(current_snapshot(&self.inner)?))
    }
    pub(super) async fn handle_watch(
        &self,
        request: Request<proto::Cursor>,
    ) -> Result<Response<WireStream<proto::Snapshot>>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let watch_permit = self
            .inner
            .watchers
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("watch_capacity"))?;
        let changes = self.inner.changes.subscribe();
        let first = current_snapshot(&self.inner)?;
        let stream = watch_stream(watch_permit, changes, first, self.inner.clone());
        Ok(Response::new(Box::pin(stream)))
    }
    pub(super) async fn handle_operation(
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
    pub(super) async fn handle_cancel(
        &self,
        request: Request<proto::CancelRequest>,
    ) -> Result<Response<proto::CancelAck>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        uuid(&command.request_id)?;
        if !self.is_active(&command)? {
            return Ok(cancel_ack(command));
        }
        let inner = self.inner.clone();
        let id = command.request_id.clone();
        let outcome = tokio::task::spawn_blocking(move || cancel_in_backend(&inner, &id))
            .await
            .map_err(|_| Status::internal("cancel_uncertain"))?;
        outcome?;
        Ok(cancel_ack(command))
    }

    /// Whether the request named by `command` is the one in flight; an unknown request or epoch is refused.
    fn is_active(&self, command: &proto::CancelRequest) -> Result<bool, Status> {
        let state = lock(&self.inner.state)?;
        fence(&state, &command.expected_epoch)?;
        if !state.requests.contains(&command.request_id) {
            return Err(refusal(tonic::Code::NotFound, "unknown_request"));
        }
        Ok(state.active.as_deref() == Some(&command.request_id))
    }
}

/// Cancels `id` in the backend. The request may have reached its terminal between the active check and the backend
/// call; a finished request is already cancelled as far as the caller can observe.
fn cancel_in_backend(inner: &Inner, id: &str) -> Result<(), Status> {
    let cancelled = lock(&inner.backend)?
        .cancel(id)
        .map_err(|_| Status::internal("cancel_uncertain"));
    if cancelled.is_err() && lock(&inner.state)?.active.as_deref() != Some(id) {
        return Ok(());
    }
    cancelled
}
