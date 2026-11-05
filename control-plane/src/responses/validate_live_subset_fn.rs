//! The JSON error body every Responses handler answers with.

#[allow(unused_imports)]
use super::*;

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
