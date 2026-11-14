//! The error answers of the Responses handlers: the JSON error body, and the queue, vision and lookup failures.

use super::{IntoResponse, Json, Response, StatusCode, json};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

pub(super) fn api_error(
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    param: Option<&'static str>,
    message: &str,
) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": kind, "param": param, "code": code}})),
    )
        .into_response()
}

pub(super) fn queue_error(error: crate::queue::Error) -> Response {
    match error {
        crate::queue::Error::Expired => api_error(
            StatusCode::GATEWAY_TIMEOUT,
            "server_error",
            "queue_timeout",
            None,
            "request exceeded the configured queue deadline before worker claim; generation was not started",
        ),
        crate::queue::Error::Closed => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "worker_not_ready",
            None,
            "the Strata worker command queue closed before request claim",
        ),
    }
}

pub(super) fn vision_error(error: crate::vision::VisionError) -> Box<Response> {
    Box::new(match error {
        crate::vision::VisionError::Invalid(message) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_image",
            Some("input"),
            &message,
        ),
        crate::vision::VisionError::Failed(message) => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "vision_encoder_failed",
            None,
            &message,
        ),
    })
}

pub(super) fn resource_not_found() -> Response {
    api_error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "response_not_found",
        Some("response_id"),
        "the stored response is unavailable",
    )
}

/// Every failed generation leaves one line in the log (the message is the one the client gets: no prompt or output
/// text). With `STRATA_DEBUG_FAILED_OUTPUT=1` the generated text of a failed streaming tool turn is logged too:
/// operator debugging only, because it is model output.
pub(super) fn log_generation_failure(message: &str) {
    crate::elog!("generation failed: {message}");
}

pub(super) fn debug_failed_output() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_DEBUG_FAILED_OUTPUT").is_some_and(|v| v == "1"))
}
