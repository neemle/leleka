//! Moved out of the parent module by STRA-338: fn metrics_document, fn supervisor_block, fn ready, fn status, fn pool_ready, fn status_body.

#[allow(unused_imports)]
use super::*;

/// The `/metrics` document. `schema_version` stays 1: the members below `generation` are the Python Monitor's
/// (`engine`, `live`, `requests`, `requests_kept`, `totals`, `hardware`, `hardware_static`, `history`, `time`) and were added
/// beside the native ones, which are unchanged.
pub async fn metrics_document(state: &AppState, all_requests: bool) -> serde_json::Value {
    let worker = *state.worker.read().await;
    let generation = worker.metrics;
    let lifecycle = state.lifecycle.snapshot();
    let queue_capacity = state.engine.as_ref().map(|engine| engine.queue_capacity());
    let queue_used = state.engine.as_ref().map(|engine| engine.queue_used());
    let memory = state.memory.status();
    let (hardware, hardware_static, telemetry, history) = state.memory.hardware();
    let busy = generation.active_since.is_some();
    let phase = telemetry["phase"].as_str();
    let engine_state = if worker.state != WorkerState::Ready {
        serde_json::to_value(worker.state).unwrap_or(serde_json::Value::Null)
    } else if busy {
        serde_json::json!(if phase == Some("prefill") {
            "reading"
        } else {
            "generating"
        })
    } else {
        serde_json::json!("idle")
    };
    let elapsed_ms = generation
        .active_since
        .map(|start| start.elapsed().as_millis().min(u64::MAX as u128) as u64);
    let live = serde_json::json!({
        "state": engine_state,
        "active": busy,
        "queued": lifecycle.generation_jobs.saturating_sub(usize::from(busy)),
        "phase": if busy { phase.map_or(serde_json::Value::Null, |p| serde_json::json!(p)) } else { serde_json::Value::Null },
        "prompt_tokens": if busy { telemetry["request"]["prompt_tokens"].clone() } else { serde_json::Value::Null },
        "generated": if busy { telemetry["request"]["generated_tokens"].clone() } else { serde_json::Value::Null },
        "elapsed_s": elapsed_ms.map(|ms| (ms as f64 / 100.0).round() / 10.0),
        "tok_s": if busy { hardware["tok_s"].clone() } else { serde_json::Value::Null },
        "tok_s_mean": if busy { hardware["tok_s_mean"].clone() } else { serde_json::Value::Null },
        "prefill_tok_s_mean": if busy { hardware["prefill_tok_s_mean"].clone() } else { serde_json::Value::Null },
        "prompt_read": null, "prompt_total": null, "max_tokens": null, "tok_s_window_s": null,
    });
    let engine = serde_json::json!({
        "model": state.model, "max_context": worker.max_context.or(worker.known_max_context),
        "images": state.vision.is_some(), "version": env!("CARGO_PKG_VERSION"),
        "api_monitor": state.monitor.enabled(),
        "settings": telemetry["settings"].clone(),
    });
    let (requests, requests_kept, totals) = match generation.history {
        Some(history) => (
            history.requests((!all_requests).then_some(RECENT_REQUESTS)),
            history.kept(),
            history.totals(),
        ),
        None => (Vec::new(), 0, serde_json::Value::Null),
    };
    serde_json::json!({
        "schema_version": 1,
        "scope": "control_plane_process",
        "model": state.model,
        "worker": worker.state,
        "up": worker.state == WorkerState::Ready,
        "active": busy,
        "active_elapsed_ms": elapsed_ms,
        "queue_capacity": queue_capacity,
        "queue_used": queue_used,
        "memory": {
            "level": memory["gate"]["level"].clone(),
            "gate_rejections": state.memory.gate_rejections(),
            "available_bytes": memory["gate"]["available_bytes"].clone(),
        },
        "generation": generation,
        "done_decode_tokens_per_second": crate::metrics::token_rate(generation.done_generated_tokens, generation.done_decode_ms),
        "engine": engine,
        "live": live,
        "requests": requests,
        "requests_kept": requests_kept,
        "totals": totals,
        "api_uptime_s": uptime_s(state),
        "supervisor": supervisor_block(),
        "hardware": hardware,
        "hardware_static": hardware_static,
        "history": history,
        "telemetry": telemetry,
        "time": state.clock.unix_time().as_secs_f64(),
    })
}

/// Seconds since the API started, on the state's clock.
pub(crate) fn uptime_s(state: &AppState) -> u64 {
    let now = state.clock.system_time();
    now.duration_since(state.started_at)
        .map_or(0, |d| d.as_secs())
}

/// The supervisor's own account (`LELEKA_STATUS_FILE`, set by `leleka run`): restarts and uptime of the service. `null` when this
/// process was not started by a supervisor, or the file cannot be read.
pub(super) fn supervisor_block() -> serde_json::Value {
    let Some(path) = std::env::var_os("LELEKA_STATUS_FILE") else {
        return serde_json::Value::Null;
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return serde_json::Value::Null;
    };
    let Ok(status) = serde_json::from_str::<serde_json::Value>(&text) else {
        return serde_json::Value::Null;
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    serde_json::json!({
        "phase": status["phase"],
        "restarts_total": status["restarts_total"],
        "uptime_s": status["started_unix"].as_u64().map(|started| now.saturating_sub(started)),
        "last_restart_reason": status["last_restart_reason"],
    })
}

pub(super) async fn ready(State(state): State<AppState>) -> (StatusCode, Json<StatusResponse>) {
    let worker = *state.worker.read().await;
    let inference_ready = worker.state == WorkerState::Ready
        && pool_ready(&state).await
        && state.tokenizer.is_some()
        && state.engine.is_some()
        && !state.lifecycle.snapshot().draining;
    let code = if inference_ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(status_body(worker, inference_ready, state.model)),
    )
}

pub(super) async fn status(State(state): State<AppState>) -> Json<StatusResponse> {
    let worker = *state.worker.read().await;
    let inference_ready = worker.state == WorkerState::Ready
        && pool_ready(&state).await
        && state.tokenizer.is_some()
        && state.engine.is_some()
        && !state.lifecycle.snapshot().draining;
    Json(status_body(worker, inference_ready, state.model))
}

/// Every member of a worker pool is ready (true without a pool).
pub(super) async fn pool_ready(state: &AppState) -> bool {
    for member in &state.pool {
        if member.read().await.state != WorkerState::Ready {
            return false;
        }
    }
    true
}

pub(super) fn status_body(
    worker: WorkerStatus,
    inference_ready: bool,
    model: Option<String>,
) -> StatusResponse {
    StatusResponse {
        service: "strata-control",
        server_pid: std::process::id(),
        model,
        version: env!("CARGO_PKG_VERSION"),
        worker: worker.state,
        ready: inference_ready,
        max_context: worker.max_context,
    }
}
