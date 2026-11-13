//! Request admission of the pool gateway: parse, select the eligible deployments, take a lease.
// The error value is the finished HTTP response: it is returned as it is, so it is large by design.
#![allow(clippy::result_large_err)]

use super::{
    AdmissionError, Bytes, Duration, Gateway, HashSet, InFlight, Response, StatusCode, Value, error, required_caps,
};

pub(super) fn parse_request(body: &Bytes) -> Result<Value, Response> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(Value::Object(v)) => Value::Object(v),
        _ => return Err(error(StatusCode::BAD_REQUEST, "invalid_json")),
    };
    if v.get("conversation").is_some_and(|v| !v.is_null())
        || v.get("background") == Some(&Value::Bool(true))
    {
        return Err(error(StatusCode::BAD_REQUEST, "unsupported_stateful_mode"));
    }
    if v.get("model").and_then(Value::as_str).is_none() {
        return Err(error(StatusCode::BAD_REQUEST, "model_required"));
    }
    Ok(v)
}

/// The deployments that serve the model (directly or by alias).
fn model_deployments(g: &Gateway, model: &str) -> Vec<usize> {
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
        .collect()
}

fn required_capabilities(v: &Value) -> HashSet<&'static str> {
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
    caps
}

/// A follow-up request goes to the worker that owns the previous response.
fn previous_owner(g: &Gateway, v: &Value) -> Result<Option<usize>, Response> {
    let Some(previous) = v.get("previous_response_id").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let owner = previous.as_str().and_then(|id| {
        g.0.owners
            .lock()
            .unwrap()
            .iter()
            .find(|(key, _)| key == id)
            .map(|(_, w)| *w)
    });
    match owner {
        Some(owner) => Ok(Some(owner)),
        None => Err(error(StatusCode::CONFLICT, "unknown_response_owner")),
    }
}

pub(super) fn select_deployments(g: &Gateway, v: &Value) -> Result<Vec<usize>, Response> {
    let model = v.get("model").and_then(Value::as_str).unwrap_or_default();
    let mut eligible = model_deployments(g, model);
    if eligible.is_empty() {
        return Err(error(StatusCode::NOT_FOUND, "unknown_model"));
    }
    let caps = required_capabilities(v);
    eligible.retain(|i| {
        caps.iter().all(|c| {
            g.0.config.deployments[*i]
                .capabilities
                .iter()
                .any(|x| x == c)
        })
    });
    if let Some(owner) = previous_owner(g, v)? {
        eligible.retain(|i| *i == owner);
    }
    if eligible.is_empty() {
        return Err(error(StatusCode::CONFLICT, "no_compatible_deployment"));
    }
    Ok(eligible)
}

pub(super) async fn admit(g: &Gateway, eligible: Vec<usize>) -> Result<InFlight, Response> {
    let timeout = Duration::from_millis(g.0.config.queue_timeout_ms);
    let lease = match g.0.pool.acquire(eligible, timeout).await {
        Ok(l) => l,
        Err(AdmissionError::Full) => {
            return Err(error(StatusCode::TOO_MANY_REQUESTS, "queue_full"));
        }
        Err(AdmissionError::Expired) => {
            return Err(error(StatusCode::GATEWAY_TIMEOUT, "queue_timeout"));
        }
        Err(_) => return Err(error(StatusCode::SERVICE_UNAVAILABLE, "admission_failed")),
    };
    let worker = lease.worker();
    Ok(InFlight {
        g: g.clone(),
        worker,
        lease: Some(lease),
        complete: false,
    })
}
