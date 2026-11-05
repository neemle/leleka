//! Moved out of the parent module by STRA-338: impl Default_for_AppState, fn router, fn health, fn lifecycle_status, fn lifecycle_precondition, fn drain ....

#[allow(unused_imports)]
use super::*;

impl Default for AppState {
    fn default() -> Self {
        let clock = crate::adapters::SystemClock::shared();
        Self {
            queue_timeout: None,
            lifecycle: Default::default(),
            api_key: None,
            model: None,
            worker: Arc::new(RwLock::new(WorkerStatus::default())),
            pool: Vec::new(),
            tokenizer: None,
            engine: None,
            responses: responses::HistoryResponseStore::shared(
                responses::ResponseHistory::default(),
            ),
            clock: clock.clone(),
            settings: Arc::new(crate::settings::Settings::default()),
            aliases: Arc::new(Vec::new()),
            cors: Arc::new(Default::default()),
            trusted_origins: Arc::new(Vec::new()),
            control: None,
            started_at: clock.system_time(),
            chat_template: None,
            mcp: None,
            vision: None,
            prefix_cache: Arc::new(Default::default()),
            memory: Arc::new(Default::default()),
            monitor: Arc::new(Default::default()),
        }
    }
}

pub fn router(state: AppState) -> Router {
    let observe = crate::request_log::Observe {
        model: state.model.clone(),
        memory: state.memory.clone(),
    };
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
            post(responses::create_route)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn_with_state(
                    state.monitor.clone(),
                    crate::request_monitor::capture,
                ))
                .layer(middleware::from_fn_with_state(
                    observe.clone(),
                    crate::request_log::observe,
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
            post(crate::chat::create)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn_with_state(
                    state.monitor.clone(),
                    crate::request_monitor::capture,
                ))
                .layer(middleware::from_fn_with_state(
                    observe.clone(),
                    crate::request_log::observe,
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
                .layer(middleware::from_fn(crate::messages::protocol))
                .layer(middleware::from_fn_with_state(
                    state.monitor.clone(),
                    crate::request_monitor::capture,
                ))
                .layer(middleware::from_fn_with_state(
                    observe.clone(),
                    crate::request_log::observe,
                )),
        )
        .route("/api/requests", get(crate::server_api::api_requests))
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

pub(super) async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

pub(super) async fn lifecycle_status(State(state): State<AppState>) -> Json<serde_json::Value> {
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

pub(super) fn lifecycle_precondition(headers: &HeaderMap) -> Option<Response> {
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

pub(super) async fn drain(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(response) = lifecycle_precondition(&headers) {
        return response;
    }
    state.lifecycle.set_draining(true);
    lifecycle_status(State(state)).await.into_response()
}

pub(super) async fn resume(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(response) = lifecycle_precondition(&headers) {
        return response;
    }
    state.lifecycle.set_draining(false);
    lifecycle_status(State(state)).await.into_response()
}

/// `GET /metrics`: the native JSON document, or its Prometheus text exposition (`?format=prometheus`, or an `Accept` that asks
/// for `text/plain` / OpenMetrics, as a Prometheus scraper sends). `?requests=all` lists every kept generation, not the last 12.
pub(super) async fn metrics(
    State(state): State<AppState>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
) -> Response {
    let accept = headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok());
    let all = query
        .as_deref()
        .is_some_and(|q| q.split('&').any(|pair| pair == "requests=all"));
    let document = metrics_document(&state, all).await;
    if crate::prometheus::wanted(query.as_deref(), accept) {
        let mut response = crate::prometheus::render(&document).into_response();
        response.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static(crate::prometheus::CONTENT_TYPE),
        );
        return response;
    }
    Json(document).into_response()
}
