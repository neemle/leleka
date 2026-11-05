//! Moved out of the parent module by STRA-338: fn responses, fn serve.

#[allow(unused_imports)]
use super::*;

pub(super) async fn responses(State(g): State<Gateway>, h: HeaderMap, body: Bytes) -> Response {
    if !g.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let mut v: Value = match serde_json::from_slice(&body) {
        Ok(Value::Object(v)) => Value::Object(v),
        _ => return error(StatusCode::BAD_REQUEST, "invalid_json"),
    };
    if v.get("conversation").is_some_and(|v| !v.is_null())
        || v.get("background") == Some(&Value::Bool(true))
    {
        return error(StatusCode::BAD_REQUEST, "unsupported_stateful_mode");
    }
    let Some(model) = v.get("model").and_then(Value::as_str) else {
        return error(StatusCode::BAD_REQUEST, "model_required");
    };
    let mut eligible: Vec<_> =
        g.0.config
            .deployments
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                d.id == model
                    || g.0
                        .config
                        .aliases
                        .get(model)
                        .is_some_and(|m| m.contains(&d.id))
            })
            .map(|(i, _)| i)
            .collect();
    if eligible.is_empty() {
        return error(StatusCode::NOT_FOUND, "unknown_model");
    }
    let mut caps = HashSet::from(["responses"]);
    required_caps(v.get("input").unwrap_or(&Value::Null), &mut caps);
    if v.get("tools")
        .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()))
    {
        caps.insert("tools");
    }
    if v.get("reasoning").is_some_and(|v| !v.is_null()) {
        caps.insert("reasoning");
    }
    if v.pointer("/text/format/type")
        .and_then(Value::as_str)
        .is_some_and(|s| s != "text")
    {
        caps.insert("structured_output");
    }
    eligible.retain(|i| {
        caps.iter().all(|c| {
            g.0.config.deployments[*i]
                .capabilities
                .iter()
                .any(|x| x == c)
        })
    });
    if let Some(previous) = v.get("previous_response_id").filter(|v| !v.is_null()) {
        let owner = previous.as_str().and_then(|id| {
            g.0.owners
                .lock()
                .unwrap()
                .iter()
                .find(|(key, _)| key == id)
                .map(|(_, w)| *w)
        });
        let Some(owner) = owner else {
            return error(StatusCode::CONFLICT, "unknown_response_owner");
        };
        eligible.retain(|i| *i == owner);
    }
    if eligible.is_empty() {
        return error(StatusCode::CONFLICT, "no_compatible_deployment");
    }
    let lease = match g
        .0
        .pool
        .acquire(eligible, Duration::from_millis(g.0.config.queue_timeout_ms))
        .await
    {
        Ok(l) => l,
        Err(AdmissionError::Full) => return error(StatusCode::TOO_MANY_REQUESTS, "queue_full"),
        Err(AdmissionError::Expired) => return error(StatusCode::GATEWAY_TIMEOUT, "queue_timeout"),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "admission_failed"),
    };
    let worker = lease.worker();
    let mut guard = InFlight {
        g: g.clone(),
        worker,
        lease: Some(lease),
        complete: false,
    };
    let d = &g.0.config.deployments[worker];
    v["model"] = Value::String(d.model.clone());
    let streaming = v.get("stream") == Some(&Value::Bool(true));
    let deadline =
        tokio::time::Instant::now() + Duration::from_millis(g.0.config.request_timeout_ms);
    let mut request =
        g.0.client
            .post(format!("{}/v1/responses", d.endpoint.trim_end_matches('/')))
            .header("content-type", "application/json")
            .body(serde_json::to_vec(&v).unwrap());
    if let Some(token) = &g.0.upstream_tokens[worker] {
        request = request.bearer_auth(token);
    }
    let response = match tokio::time::timeout_at(deadline, request.send()).await {
        Ok(Ok(r)) => r,
        _ => return error(StatusCode::BAD_GATEWAY, "upstream_unavailable"),
    };
    let code = response.status();
    let is_sse = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.starts_with("text/event-stream"));
    if code.is_success() && streaming && !is_sse {
        return error(StatusCode::BAD_GATEWAY, "upstream_stream_type");
    }
    let content_type = if is_sse {
        "text/event-stream"
    } else {
        "application/json"
    };
    let mut result = if streaming && code.is_success() {
        let stream = response.bytes_stream();
        let stream = futures_util::stream::unfold(
            (Box::pin(stream), guard, Terminal::default(), false),
            move |(mut source, mut guard, mut terminal, done)| async move {
                if done {
                    return None;
                }
                match tokio::time::timeout_at(deadline, source.next()).await {
                    Ok(Some(Ok(bytes))) => {
                        terminal.feed(&bytes);
                        if let Some(id) = terminal.response_id.take() {
                            guard.g.remember(id, guard.worker);
                        }
                        Some((
                            Ok::<_, std::io::Error>(bytes),
                            (source, guard, terminal, false),
                        ))
                    }
                    Ok(None) => {
                        guard.complete = terminal.complete;
                        if terminal.complete {
                            if let Some(id) = terminal.response_id.take() {
                                guard.g.remember(id, guard.worker);
                            }
                            None
                        } else {
                            Some((
                                Err(std::io::Error::other("upstream missing terminal event")),
                                (source, guard, terminal, true),
                            ))
                        }
                    }
                    _ => Some((
                        Err(std::io::Error::other("upstream stream interrupted")),
                        (source, guard, terminal, true),
                    )),
                }
            },
        );
        (code, Body::from_stream(stream)).into_response()
    } else {
        let mut data = Vec::new();
        let mut stream = response.bytes_stream();
        loop {
            match tokio::time::timeout_at(deadline, stream.next()).await {
                Ok(Some(Ok(bytes))) if data.len() + bytes.len() <= 8 * 1024 * 1024 => {
                    data.extend_from_slice(&bytes)
                }
                Ok(None) => break,
                _ => return error(StatusCode::BAD_GATEWAY, "upstream_body_failed"),
            }
        }
        if code.is_success() {
            let parsed = serde_json::from_slice::<Value>(&data).ok();
            if !matches!(
                parsed
                    .as_ref()
                    .and_then(|v| v.get("status"))
                    .and_then(Value::as_str),
                Some("completed" | "failed" | "incomplete")
            ) {
                return error(StatusCode::BAD_GATEWAY, "upstream_missing_terminal_status");
            }
            if let Some(id) = parsed
                .as_ref()
                .and_then(|v| v.get("id"))
                .and_then(Value::as_str)
            {
                g.remember(id.into(), worker);
            }
        }
        guard.complete = true;
        (code, Body::from(data)).into_response()
    };
    result
        .headers_mut()
        .insert("content-type", content_type.parse().unwrap());
    result
        .headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    // IDs are validated as HTTP values instead of panicking on administrator input.
    if let Ok(id) = d.id.parse() {
        result.headers_mut().insert("x-strata-deployment", id);
    }
    result
}

pub async fn serve(config: Config) -> Result<(), Box<dyn std::error::Error>> {
    let address = config.listen;
    let g = Gateway::new(config)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    leleka_obs::emit_always(
        leleka_obs::Level::Info,
        "gateway",
        "listening",
        &[
            ("addr", listener.local_addr()?.to_string().as_str().into()),
            ("msg", "Strata pool listening".into()),
        ],
    );
    axum::serve(listener, g.router())
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
