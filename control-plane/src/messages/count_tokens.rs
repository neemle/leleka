//! `POST /v1/messages/count_tokens`: the Messages request counted through the native token counter.

use super::{
    AppState, CountRequest, IntoResponse, Json, JsonRejection, Response, State, StatusCode, Value, error, json,
    responses, to_bytes,
};
#[cfg(test)]
use super::Block;

pub async fn count_tokens(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let value = match body {
        Ok(Json(value)) => value,
        Err(e) => return error(e.status(), &e.body_text()),
    };
    let request: CountRequest = match serde_json::from_value(value) {
        Ok(request) => request,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let native = match request.into_responses() {
        Ok(value) => value,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e),
    };
    let response = responses::count_input_tokens(State(state), Ok(Json(native))).await;
    if !response.status().is_success() {
        return response; // Route middleware normalizes native errors.
    }
    let bytes = to_bytes(response.into_body(), 1024).await;
    if let Ok(bytes) = bytes
        && let Ok(value) = serde_json::from_slice::<Value>(&bytes)
        && let Some(count) = value["input_tokens"].as_u64()
    {
        return Json(json!({"input_tokens":count})).into_response();
    }
    error(StatusCode::BAD_GATEWAY, "invalid native token count")
}
