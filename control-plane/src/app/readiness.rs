//! `/ready` and `/status`: whether the engine can take a request, and the service status body.

use super::{AppState, Json, State, StatusCode, StatusResponse, WorkerState, WorkerStatus};

pub(super) async fn ready(State(state): State<AppState>) -> (StatusCode, Json<StatusResponse>) {
    let inference_ready = inference_ready(&state).await;
    let worker = *state.engine.worker.read().await;
    let code = if inference_ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (code, Json(status_body(worker, inference_ready, state.model.name)))
}

pub(super) async fn status(State(state): State<AppState>) -> Json<StatusResponse> {
    let inference_ready = inference_ready(&state).await;
    let worker = *state.engine.worker.read().await;
    Json(status_body(worker, inference_ready, state.model.name))
}

/// Whether this service would take a request now: the engine ready, every member of a pool ready, the
/// tokenizer and the queue attached, and not draining. `/ready`, `/status` and the status page answer with it.
pub(crate) async fn inference_ready(state: &AppState) -> bool {
    let engine_ready = state.engine.worker.read().await.state == WorkerState::Ready;
    engine_ready
        && pool_ready(state).await
        && state.model.tokenizer.is_some()
        && state.engine.client.is_some()
        && !state.lifecycle.snapshot().draining
}

/// Every member of a worker pool is ready (true without a pool).
pub(super) async fn pool_ready(state: &AppState) -> bool {
    for member in &state.engine.pool {
        if member.read().await.state != WorkerState::Ready {
            return false;
        }
    }
    true
}

pub(super) fn status_body(worker: WorkerStatus, inference_ready: bool, model: Option<String>) -> StatusResponse {
    StatusResponse {
        service: "leleka-control-plane",
        server_pid: std::process::id(),
        model,
        version: env!("CARGO_PKG_VERSION"),
        worker: worker.state,
        ready: inference_ready,
        max_context: worker.max_context,
    }
}
