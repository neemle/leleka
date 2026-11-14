//! The status and settings routes: `/slots`, `/v1/prefix_match`, `/v1/status`, `/settings` (read, and write from the
//! app's own page only), and the `/load` and `/unload` posts.

use super::{
    AppState, Bytes, HeaderMap, Outcome, Response, State, StatusCode, UNIX_EPOCH, Value, WorkerState, WorkerStatus,
    context_of, error_body, header_str, is_busy, is_loaded, json, load, load_error_response, machine_view, now_s,
    own_page, reply, unload,
};

/// `GET /slots`: one slot while the engine is loaded, none otherwise.
pub async fn slots(State(state): State<AppState>) -> Response {
    let worker = *state.engine.worker.read().await;
    if !is_loaded(&worker) {
        return reply(StatusCode::OK, json!([]));
    }
    reply(
        StatusCode::OK,
        json!([{"id": 0, "n_ctx": context_of(&worker),
                "is_processing": is_busy(&state, &worker)}]),
    )
}

/// `POST /v1/prefix_match`: how many tokens of a prompt this runtime's prefix cache holds, for a pool router. Body
/// `{"block_hashes": ["<16 hex>", ...], "namespace": "<16 hex>"}`: the chain values of the prompt's full blocks in
/// order (see `docs/prefix-cache.md`); `namespace` is optional. The answer comes from the engine's last summary.
pub async fn v1_prefix_match(State(state): State<AppState>, body: Bytes) -> Response {
    let parsed: Result<Value, _> = serde_json::from_slice(&body);
    let Ok(request) = parsed else {
        return invalid_request("the body must be a JSON object");
    };
    let hashes: Option<Vec<String>> = request["block_hashes"]
        .as_array()
        .and_then(|list| list.iter().map(|h| h.as_str().map(str::to_owned)).collect());
    let Some(hashes) = hashes else {
        return invalid_request("block_hashes must be an array of hex strings");
    };
    match state
        .model
        .prefix_cache
        .prefix_match(request["namespace"].as_str(), &hashes)
    {
        Ok(answer) => reply(StatusCode::OK, answer),
        Err(error) => invalid_request(&format!(
            "{error:?}: at most {} lowercase-hex 16-digit chain values",
            crate::prefix_view::MAX_HASHES
        )),
    }
}

/// The 400 of the prefix-match route.
fn invalid_request(message: &str) -> Response {
    reply(
        StatusCode::BAD_REQUEST,
        json!({"error": {"message": message, "type": "invalid_request"}}),
    )
}

/// `GET /v1/status`: what this server is and does, for a client that would rather ask than guess.
pub async fn v1_status(State(state): State<AppState>) -> Response {
    reply(StatusCode::OK, status_value(&state).await)
}

pub(super) async fn status_value(state: &AppState) -> Value {
    let worker = *state.engine.worker.read().await;
    let context = context_of(&worker);
    let started = state
        .services
        .started_at
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut body = json!({
        "service": "strata", "model": state.model.name,
        "loaded": is_loaded(&worker), "auto_load": state.engine.control.is_some(),
        "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                              "constrained_decoding": false, "stream_buffered": true},
        "engine": env!("CARGO_PKG_VERSION"),
        "started": started,
        "uptime_s": crate::app::uptime_s(state),
        "cache_max_tokens": context,
        "context": {"native": context, "max_positions": context},
        "concurrency": {"serving": 1, "requested": 1},
        "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
        "vision": {"enabled": state.model.vision.is_some(), "available": state.model.vision.is_some(), "error": null},
        "activity": activity_value(state, &worker),
        "last_timings": last_timings(&worker),
        "machine": machine_view(&state.model.memory),
        "memory": state.model.memory.status(),
    });
    add_prefix_cache(&mut body, state);
    body
}

/// Requests started, in flight and the time of the last one.
fn activity_value(state: &AppState, worker: &WorkerStatus) -> Value {
    let lifecycle = state.lifecycle.snapshot();
    let busy = worker.metrics.active_since.is_some();
    let queued = lifecycle.generation_jobs.saturating_sub(usize::from(busy));
    let last_at = worker
        .last_activity
        .map(|at| now_s().saturating_sub(at.elapsed().as_secs()));
    json!({"requests": worker.metrics.started, "in_flight": usize::from(busy) + queued,
           "last_request_at": last_at})
}

/// The timings of the last finished request, or null before the first one.
fn last_timings(worker: &WorkerStatus) -> Option<Value> {
    worker.metrics.last_done.map(|done| {
        let mut value = leleka_serving_policy::timings::request_timings(
            &leleka_serving_policy::timings::Last {
                prompt_tokens: done.prompt_tokens,
                generated: done.generated_tokens,
                prompt_ms: done.prefill_ms,
                decode_ms: done.decode_ms,
                reused: done.reused_tokens,
                drafts_offered: done.drafts_offered,
                drafts_accepted: done.drafts_accepted,
            },
            done.generated_tokens,
        );
        value["at"] = json!(now_s());
        value
    })
}

/// Present only when a prefix cache exists: the Python server's status has no such key (golden http_surface).
fn add_prefix_cache(body: &mut Value, state: &AppState) {
    let prefix = json!(state.model.prefix_cache.status());
    if !prefix.is_null() {
        body["prefix_cache"] = prefix;
    }
}

/// `GET /settings`.
pub async fn settings_get(State(state): State<AppState>) -> Response {
    let shared = state.services.settings.shared();
    reply(
        StatusCode::OK,
        json!({"shared": !shared.is_empty(), "defaults": shared.to_json()}),
    )
}

pub(super) fn own_page_check(
    state: &AppState,
    headers: &HeaderMap,
    what: &str,
) -> Result<(), Box<Response>> {
    own_page(
        what,
        header_str(headers, "content-type"),
        header_str(headers, "origin"),
        header_str(headers, "host"),
        &state.http.trusted_origins,
    )
    .map_err(|e| {
        Box::new(reply(
            StatusCode::from_u16(e.status()).unwrap_or(StatusCode::FORBIDDEN),
            error_body(None, &e.message()),
        ))
    })
}

/// Log whether other apps share the Chat settings now, and answer with the shared defaults.
fn shared_reply(shared: &leleka_serving_policy::shared::SharedDefaults) -> Response {
    if shared.is_empty() {
        crate::elog!("other apps use their own settings again");
    } else {
        crate::elog!("other apps now use the Chat settings: {}", shared.to_json());
    }
    reply(
        StatusCode::OK,
        json!({"shared": !shared.is_empty(), "defaults": shared.to_json()}),
    )
}

/// `POST /settings`: replace the Chat settings every client gets for what it leaves out. They change
/// what every client gets, so only the app's own page may set them.
pub async fn settings_post(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(response) = own_page_check(&state, &headers, "settings can be changed") {
        return *response;
    }
    let value = match optional_json_body(&body) {
        Ok(value) => value,
        Err(response) => return *response,
    };
    let defaults = value.get("defaults").cloned().unwrap_or(Value::Null);
    match state.services.settings.set_shared(&defaults) {
        Ok(shared) => shared_reply(&shared),
        Err(message) => reply(
            StatusCode::BAD_REQUEST,
            error_body(Some("invalid_request_error"), &message),
        ),
    }
}

/// `POST /unload`: give the GPU back now (between requests).
pub async fn unload_post(State(state): State<AppState>) -> Response {
    let outcome = unload(&state, None).await;
    reply(
        if outcome == Outcome::Busy {
            StatusCode::CONFLICT
        } else {
            StatusCode::OK
        },
        json!({"status": outcome.as_str()}),
    )
}

/// `POST /load`: load now, e.g. ahead of a request.
pub async fn load_post(State(state): State<AppState>) -> Response {
    state.engine.worker.write().await.last_activity = Some(state.services.clock.now());
    if state.engine.worker.read().await.state == WorkerState::Ready {
        return reply(StatusCode::OK, json!({"status": "loaded"}));
    }
    match load(&state).await {
        Ok(()) => reply(StatusCode::OK, json!({"status": "loaded"})),
        Err(error) => load_error_response(&error),
    }
}

/// The request body as JSON; an empty body is an empty object, and a body that is not JSON is a 400.
fn optional_json_body(body: &Bytes) -> Result<Value, Box<Response>> {
    if body.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice(body).map_err(|error| {
        Box::new(reply(
            StatusCode::BAD_REQUEST,
            error_body(Some("invalid_request_error"), &error.to_string()),
        ))
    })
}

/// The shared prelude of `POST /v1/load` and `/v1/unload`: a JSON object body, own page only, and
/// the right model.
pub(super) fn model_control_prelude(
    state: &AppState,
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<(), Box<Response>> {
    let value = optional_json_body(body)?;
    let Some(object) = value.as_object() else {
        return Err(Box::new(reply(
            StatusCode::BAD_REQUEST,
            error_body(Some("invalid_request_error"), "send a JSON object"),
        )));
    };
    own_page_check(state, headers, "the model can be loaded or unloaded")?;
    match object.get("model") {
        None | Some(Value::Null) => {}
        Some(Value::String(name)) if state.model.name.as_deref() == Some(name.as_str()) => {}
        Some(_) => {
            return Err(Box::new(reply(
                StatusCode::NOT_FOUND,
                error_body(None, "model not found"),
            )));
        }
    }
    Ok(())
}
