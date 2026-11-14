//! Server state helpers of the runtime RPC: mutex locking that maps poisoning to a status, request checks (uuid, size
//! bound, epoch fence), mapping of backend errors to gRPC statuses, operation digests, and building and publishing the
//! state snapshot that watchers receive.

use super::{
    Digest, Inner, Message, Mutex, PROTOCOL_VERSION, Sha256, State, Status, Uuid, api, capabilities_to_proto,
    loaded_to_proto, proto, refresh_capabilities, refusal,
};

pub(super) fn lock<T>(mutex: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>, Status> {
    mutex
        .lock()
        .map_err(|_| Status::internal("runtime_state_unavailable"))
}
pub(super) fn uuid(value: &str) -> Result<(), Status> {
    if Uuid::parse_str(value).is_err() || value.len() != 36 {
        return Err(refusal(tonic::Code::InvalidArgument, "invalid_uuid"));
    }
    Ok(())
}
pub(super) fn backend_status(error: &api::BackendError) -> Status {
    let (code, reason) = match error.code {
        api::ErrorCode::InvalidRequest => (tonic::Code::InvalidArgument, "invalid_generation"),
        api::ErrorCode::UnsupportedModel => (tonic::Code::FailedPrecondition, "unsupported_model"),
        api::ErrorCode::ResourceExhausted => (tonic::Code::ResourceExhausted, "runtime_capacity"),
        api::ErrorCode::BackendUnavailable => (tonic::Code::Unavailable, "backend_unavailable"),
        api::ErrorCode::Internal => (tonic::Code::Internal, "backend_failed"),
    };
    // Unavailable/Internal can be a delivered-command acknowledgement failure.
    // Only the facade's validation/capacity errors prove nonacceptance.
    if matches!(
        error.code,
        api::ErrorCode::BackendUnavailable | api::ErrorCode::Internal
    ) {
        Status::new(code, reason)
    } else {
        refusal(code, reason)
    }
}
pub(super) fn bounded<T: Message>(value: &T, limit: usize) -> Result<(), Status> {
    if value.encoded_len() > limit {
        return Err(refusal(tonic::Code::ResourceExhausted, "message_limit"));
    }
    Ok(())
}
pub(super) fn operation_digest<T: Message>(kind: &[u8], value: &T) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(kind);
    hash.update(value.encode_to_vec());
    hash.finalize().into()
}
pub(super) fn fence(state: &State, epoch: &str) -> Result<(), Status> {
    if epoch != state.epoch {
        return Err(refusal(tonic::Code::FailedPrecondition, "epoch_mismatch"));
    }
    Ok(())
}
pub(super) fn snapshot(state: &State) -> proto::Snapshot {
    proto::Snapshot {
        protocol_version: PROTOCOL_VERSION,
        backend_api_version: u32::from(api::BACKEND_API_VERSION),
        epoch: state.epoch.clone(),
        sequence: state.sequence,
        full_snapshot: true,
        transport_ready: !state.stopping,
        model_ready: state
            .loaded
            .as_ref()
            .is_some_and(|m| state.capabilities.supports(&m.descriptor))
            && !state.stopping,
        loaded: if state.stopping {
            None
        } else {
            state.loaded.as_ref().map(loaded_to_proto)
        },
        capabilities: Some(if state.stopping {
            proto::Capabilities::default()
        } else {
            capabilities_to_proto(&state.capabilities)
        }),
        active_request_id: state.active.clone().unwrap_or_default(),
        prefix_cache_json: unless_stopping(state, &state.prefix_cache_json),
        memory_json: unless_stopping(state, &state.memory_json),
        telemetry_json: unless_stopping(state, &state.telemetry_json),
    }
}
/// A report document of the snapshot: empty once the server is stopping.
fn unless_stopping(state: &State, document: &str) -> String {
    if state.stopping {
        String::new()
    } else {
        document.to_owned()
    }
}
/// The loaded model when `handle` names it; any other handle is stale.
pub(super) fn loaded_with_handle(state: &State, handle: &str) -> Result<api::LoadedModel, Status> {
    state
        .loaded
        .as_ref()
        .filter(|m| m.handle == handle)
        .cloned()
        .ok_or_else(|| refusal(tonic::Code::FailedPrecondition, "stale_model_handle"))
}
/// The status proves the command was not accepted by the backend (so its identity may be retried).
pub(super) fn proves_nonacceptance(status: &Status) -> bool {
    status
        .metadata()
        .get("x-leleka-accepted")
        .and_then(|v| v.to_str().ok())
        == Some("false")
}
pub(super) fn publish(inner: &Inner, state: &mut State) {
    // Saturation closes future mutations rather than wrapping the cursor.
    state.sequence = state.sequence.saturating_add(1);
    let _ = inner.changes.send(snapshot(state));
}
pub(super) fn current_snapshot(inner: &Inner) -> Result<proto::Snapshot, Status> {
    refresh_capabilities(inner);
    let state = lock(&inner.state)?;
    Ok(snapshot(&state))
}
