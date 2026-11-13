//! The upstream call of the pool gateway: send the request, classify the answer, set the response headers.
// The error value is the finished HTTP response: it is returned as it is, so it is large by design.
#![allow(clippy::result_large_err)]

use super::{Gateway, Response, StatusCode, Value, error};

pub(super) async fn send_upstream(
    g: &Gateway,
    worker: usize,
    v: &Value,
    deadline: tokio::time::Instant,
) -> Result<reqwest::Response, Response> {
    let d = &g.0.config.deployments[worker];
    let mut request =
        g.0.client
            .post(format!("{}/v1/responses", d.endpoint.trim_end_matches('/')))
            .header("content-type", "application/json")
            .body(serde_json::to_vec(v).unwrap());
    if let Some(token) = &g.0.upstream_tokens[worker] {
        request = request.bearer_auth(token);
    }
    match tokio::time::timeout_at(deadline, request.send()).await {
        Ok(Ok(r)) => Ok(r),
        _ => Err(error(StatusCode::BAD_GATEWAY, "upstream_unavailable")),
    }
}

/// Whether the answer is a server-sent event stream; a successful stream request must get one.
pub(super) fn stream_kind(
    response: &reqwest::Response,
    code: reqwest::StatusCode,
    streaming: bool,
) -> Result<bool, Response> {
    let is_sse = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.starts_with("text/event-stream"));
    if code.is_success() && streaming && !is_sse {
        return Err(error(StatusCode::BAD_GATEWAY, "upstream_stream_type"));
    }
    Ok(is_sse)
}

pub(super) fn response_headers(result: &mut Response, is_sse: bool, deployment: &str) {
    let content_type = if is_sse {
        "text/event-stream"
    } else {
        "application/json"
    };
    result
        .headers_mut()
        .insert("content-type", content_type.parse().unwrap());
    result
        .headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    // IDs are validated as HTTP values instead of panicking on administrator input.
    if let Ok(id) = deployment.parse() {
        result.headers_mut().insert("x-strata-deployment", id);
    }
}
