//! Moved out of the parent module by STRA-338: fn queue_error, fn create_route.

#[allow(unused_imports)]
use super::*;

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

/// The `/v1/responses` route: [`create`] with the body read and parse timed.
pub async fn create_route(
    state: State<AppState>,
    body: Result<TracedJson, JsonRejection>,
) -> Response {
    create(state, body.map(|traced| traced.0)).await
}
