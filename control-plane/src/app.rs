use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Serialize;
use tokio::sync::{RwLock, mpsc};

use crate::{
    responses,
    tokenizer::Tokenizer,
    worker::{GenerationCommand, WorkerState, WorkerStatus},
};

#[derive(Clone)]
pub struct AppState {
    pub queue_timeout: Option<std::time::Duration>,
    pub lifecycle: crate::lifecycle::Lifecycle,
    pub api_key: Option<Arc<crate::auth::ApiKey>>,
    pub model: Option<String>,
    pub worker: Arc<RwLock<WorkerStatus>>,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub generation: Option<mpsc::Sender<GenerationCommand>>,
    pub response_history: Arc<RwLock<responses::ResponseHistory>>,
    pub settings: Arc<crate::settings::Settings>,
    /// Other names of the model (`aliases` in the config), answered like the model's own.
    pub aliases: Arc<Vec<String>>,
    /// Browser pages of these origins may call `/v1/*`.
    pub cors: Arc<leleka_serving_policy::cors::Cors>,
    /// Origins that count as this server's own page for `/settings` and `/v1/load|unload`.
    pub trusted_origins: Arc<Vec<String>>,
    /// Administrative channel to the worker supervisor (load/unload); `None` without a worker.
    pub control: Option<mpsc::Sender<crate::worker::Control>>,
    pub started_at: std::time::SystemTime,
    /// Source of the model's chat template, served by `/props`.
    pub chat_template: Option<Arc<str>>,
    /// The MCP servers configured for the operator (`GET /mcp`).
    pub mcp: Option<Arc<crate::mcp::Hub>>,
    /// The resident image encoder (`vision` in the config); `None`: this server cannot read images.
    pub vision: Option<Arc<crate::vision::Vision>>,
    /// The engine's prefix-cache summary for a pool router (`GET /v1/status`, `POST /v1/prefix_match`).
    pub prefix_cache: Arc<crate::prefix_view::PrefixView>,
    /// The engine's memory-governor report: the pressure gate and the numbers behind `GET /v1/status` `memory` (`docs/memory-safety.md`).
    pub memory: Arc<crate::memory_view::MemoryView>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            queue_timeout: None,
            lifecycle: Default::default(),
            api_key: None,
            model: None,
            worker: Arc::new(RwLock::new(WorkerStatus::default())),
            tokenizer: None,
            generation: None,
            response_history: Arc::new(RwLock::new(responses::ResponseHistory::default())),
            settings: Arc::new(crate::settings::Settings::default()),
            aliases: Arc::new(Vec::new()),
            cors: Arc::new(Default::default()),
            trusted_origins: Arc::new(Vec::new()),
            control: None,
            started_at: std::time::SystemTime::now(),
            chat_template: None,
            mcp: None,
            vision: None,
            prefix_cache: Arc::new(Default::default()),
            memory: Arc::new(Default::default()),
        }
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Serialize)]
struct StatusResponse {
    service: &'static str,
    server_pid: u32,
    model: Option<String>,
    version: &'static str,
    worker: WorkerState,
    ready: bool,
    max_context: Option<usize>,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/status", get(status))
        .route("/metrics", get(metrics))
        .route("/api/health", get(crate::server_api::api_health))
        .route("/props", get(crate::server_api::props))
        .route("/slots", get(crate::server_api::slots))
        .route("/v1/status", get(crate::server_api::v1_status))
        .route("/v1/prefix_match", post(crate::server_api::v1_prefix_match))
        .route("/v1/reconfigure", post(crate::server_api::v1_reconfigure))
        .route("/mcp", get(crate::server_api::mcp_status))
        .route(
            "/settings",
            get(crate::server_api::settings_get).post(crate::server_api::settings_post),
        )
        .route("/load", post(crate::server_api::load_post))
        .route("/unload", post(crate::server_api::unload_post))
        .route("/v1/load", post(crate::server_api::v1_load))
        .route("/v1/unload", post(crate::server_api::v1_unload))
        .route("/models", get(crate::models_api::list))
        .route("/v1/models", get(crate::models_api::list))
        .route("/v1/models/{id}", get(crate::models_api::retrieve))
        .route(
            "/v1/responses",
            post(responses::create_route).layer(middleware::from_fn_with_state(
                state.lifecycle.clone(),
                crate::lifecycle::admit,
            )),
        )
        .route(
            "/v1/responses/input_tokens",
            post(responses::count_input_tokens).layer(middleware::from_fn_with_state(
                state.lifecycle.clone(),
                crate::lifecycle::admit,
            )),
        )
        .route(
            "/v1/chat/completions",
            post(crate::chat::create).layer(middleware::from_fn_with_state(
                state.lifecycle.clone(),
                crate::lifecycle::admit,
            )),
        )
        .route(
            "/v1/messages/count_tokens",
            post(crate::messages::count_tokens)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn(crate::messages::protocol)),
        )
        .route(
            "/v1/messages",
            post(crate::messages::create)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn(crate::messages::protocol)),
        )
        .route("/admin/lifecycle", get(lifecycle_status))
        .route(
            "/v1/responses/{id}",
            get(responses::retrieve).delete(responses::delete),
        )
        .route(
            "/v1/responses/{id}/input_items",
            get(responses::input_items),
        )
        .route("/admin/drain", post(drain))
        .route("/admin/resume", post(resume))
        .fallback(crate::server_api::not_found)
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.api_key.clone(),
            crate::auth::authorize,
        ))
        // Outermost: a browser's credential-less preflight is answered before authentication.
        .layer(middleware::from_fn_with_state(
            state.cors.clone(),
            crate::server_api::cors_layer,
        ))
        .with_state(state)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn lifecycle_status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let worker = *state.worker.read().await;
    let lifecycle = state.lifecycle.snapshot();
    let drained = lifecycle.draining
        && lifecycle.requests_in_flight == 0
        && lifecycle.generation_jobs == 0
        && worker.metrics.active_since.is_none()
        && matches!(
            worker.state,
            WorkerState::Ready | WorkerState::Unconfigured | WorkerState::Unloaded
        );
    Json(
        serde_json::json!({"service":"strata-control", "server_pid":std::process::id(), "model":state.model,
        "draining":lifecycle.draining,
        "shutting_down":lifecycle.shutting_down,
        "max_in_flight_requests":lifecycle.max_in_flight_requests,
        "available_request_slots":lifecycle.max_in_flight_requests.saturating_sub(lifecycle.requests_in_flight),
        "requests_in_flight":lifecycle.requests_in_flight, "generation_jobs":lifecycle.generation_jobs,
        "drained":drained, "worker":worker.state}),
    )
}

fn lifecycle_precondition(headers: &HeaderMap) -> Option<Response> {
    let mut values = headers.get_all("x-strata-expected-pid").iter();
    let value = values.next()?;
    let pid = value
        .to_str()
        .ok()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|n| *n > 0);
    if values.next().is_some() || pid.is_none() {
        return Some((StatusCode::BAD_REQUEST, Json(serde_json::json!({"error":{"code":"invalid_expected_pid","message":"expected PID must be one positive integer"}}))).into_response());
    }
    if pid != Some(std::process::id()) {
        return Some((StatusCode::CONFLICT, Json(serde_json::json!({"error":{"code":"process_identity_changed","message":"native process no longer matches expected PID; admission unchanged"}}))).into_response());
    }
    None
}

async fn drain(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(response) = lifecycle_precondition(&headers) {
        return response;
    }
    state.lifecycle.set_draining(true);
    lifecycle_status(State(state)).await.into_response()
}

async fn resume(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(response) = lifecycle_precondition(&headers) {
        return response;
    }
    state.lifecycle.set_draining(false);
    lifecycle_status(State(state)).await.into_response()
}

async fn metrics(State(state): State<AppState>) -> Json<serde_json::Value> {
    let worker = *state.worker.read().await;
    let generation = worker.metrics;
    let queue_capacity = state.generation.as_ref().map(mpsc::Sender::max_capacity);
    let queue_used = state
        .generation
        .as_ref()
        .map(|sender| sender.max_capacity() - sender.capacity());
    Json(serde_json::json!({
        "schema_version": 1,
        "scope": "control_plane_process",
        "model": state.model,
        "worker": worker.state,
        "active": generation.active_since.is_some(),
        "active_elapsed_ms": generation.active_since.map(|start| start.elapsed().as_millis().min(u64::MAX as u128) as u64),
        "queue_capacity": queue_capacity,
        "queue_used": queue_used,
        "memory": {
            "level": state.memory.status()["gate"]["level"].clone(),
            "gate_rejections": state.memory.gate_rejections(),
            "available_bytes": state.memory.status()["gate"]["available_bytes"].clone(),
        },
        "generation": generation,
        "done_decode_tokens_per_second": crate::metrics::token_rate(generation.done_generated_tokens, generation.done_decode_ms),
    }))
}

async fn ready(State(state): State<AppState>) -> (StatusCode, Json<StatusResponse>) {
    let worker = *state.worker.read().await;
    let inference_ready = worker.state == WorkerState::Ready
        && state.tokenizer.is_some()
        && state.generation.is_some()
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

async fn status(State(state): State<AppState>) -> Json<StatusResponse> {
    let worker = *state.worker.read().await;
    let inference_ready = worker.state == WorkerState::Ready
        && state.tokenizer.is_some()
        && state.generation.is_some()
        && !state.lifecycle.snapshot().draining;
    Json(status_body(worker, inference_ready, state.model))
}

fn status_body(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn conditional_admission_rejects_stale_or_ambiguous_pid_before_mutation() {
        let state = AppState::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = router(state.clone());
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let client = reqwest::Client::new();
        for (path, initial) in [("drain", false), ("resume", true)] {
            state.lifecycle.set_draining(initial);
            for (value, status) in [
                ("0".to_string(), 400),
                ("bad".into(), 400),
                ((std::process::id() + 1).to_string(), 409),
            ] {
                let response = client
                    .post(format!("{url}/admin/{path}"))
                    .header("x-strata-expected-pid", value)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(response.status().as_u16(), status);
                assert_eq!(state.lifecycle.snapshot().draining, initial);
            }
            let duplicate = client
                .post(format!("{url}/admin/{path}"))
                .header("x-strata-expected-pid", std::process::id())
                .header("x-strata-expected-pid", std::process::id())
                .send()
                .await
                .unwrap();
            assert_eq!(duplicate.status(), StatusCode::BAD_REQUEST);
            assert_eq!(state.lifecycle.snapshot().draining, initial);
            let response = client
                .post(format!("{url}/admin/{path}"))
                .header("x-strata-expected-pid", std::process::id())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value =
                serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(value["server_pid"], std::process::id());
            assert_eq!(value["service"], "strata-control");
            assert_eq!(value["draining"], !initial);
        }
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn drain_rejects_new_requests_before_json_parsing_and_resume_is_idempotent() {
        let state = AppState::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = router(state.clone());
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let client = reqwest::Client::new();
        for _ in 0..2 {
            let response = client
                .post(format!("{url}/admin/drain"))
                .send()
                .await
                .unwrap();
            let data: serde_json::Value =
                serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(data["draining"], true);
            assert_eq!(data["drained"], true);
        }
        let response = client
            .post(format!("{url}/v1/responses"))
            .header("content-type", "application/json")
            .body("invalid json")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(response.text().await.unwrap().contains("runtime_draining"));
        assert_eq!(state.lifecycle.snapshot().requests_in_flight, 0);
        let job = state.lifecycle.generation();
        assert_eq!(
            lifecycle_status(State(state.clone())).await.0["drained"],
            false
        );
        drop(job);
        state.worker.write().await.state = WorkerState::Restarting;
        assert_eq!(
            lifecycle_status(State(state.clone())).await.0["drained"],
            false
        );
        for _ in 0..2 {
            let response = client
                .post(format!("{url}/admin/resume"))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        let response = client
            .post(format!("{url}/v1/responses"))
            .header("content-type", "application/json")
            .body("invalid json")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let _ = response.text().await.unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn metrics_expose_activity_without_changing_discovery() {
        let (sender, mut receiver) = mpsc::channel(2);
        let state = AppState {
            generation: Some(sender.clone()),
            ..Default::default()
        };
        let initial_status = serde_json::to_value(status(State(state.clone())).await.0).unwrap();
        let initial_metrics = metrics(State(state.clone())).await.0;
        assert_eq!(initial_metrics["active"], false);
        assert!(initial_metrics["done_decode_tokens_per_second"].is_null());
        let (result, _rx) = tokio::sync::oneshot::channel();
        sender
            .send(GenerationCommand {
                queue: None,
                activity: None,
                request: crate::wire::Generate {
                    token_ids: vec![10],
                    max_new: 1,
                    ..Default::default()
                },
                result: crate::worker::GenerationResult::Buffered(result),
            })
            .await
            .unwrap();
        state.worker.write().await.metrics.start();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/metrics", listener.local_addr().unwrap());
        let router = router(state.clone());
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let response = reqwest::get(url).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "application/json");
        let body: serde_json::Value =
            serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(body["active"], true);
        assert!(body["active_elapsed_ms"].is_u64());
        assert_eq!(body["generation"]["started"], 1);
        assert_eq!(body["queue_capacity"], 2);
        assert_eq!(body["queue_used"], 1);
        assert!(body["generation"].get("active_since").is_none());
        assert_eq!(
            serde_json::to_value(status(State(state.clone())).await.0).unwrap(),
            initial_status
        );
        receiver.recv().await.unwrap();
        assert_eq!(metrics(State(state)).await.0["queue_used"], 0);
        server.abort();
    }
}
