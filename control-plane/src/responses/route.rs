//! `POST /v1/responses` as the route sees it: the handler `create` behind the admission and API key layers.

use super::{AppState, JsonRejection, Response, State, TracedJson, create};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

/// The `/v1/responses` route: [`create`] with the body read and parse timed.
pub async fn create_route(
    state: State<AppState>,
    body: Result<TracedJson, JsonRejection>,
) -> Response {
    create(state, body.map(|traced| traced.0)).await
}
