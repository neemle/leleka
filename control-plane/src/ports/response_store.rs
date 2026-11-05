//! Stored Responses (`store: true`, `previous_response_id`, `GET/DELETE /v1/responses/{id}`).

use serde_json::Value;

use super::BoxFuture;

/// `after`, `limit` and `order` of `GET /v1/responses/{id}/input_items`.
#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputItemsQuery {
    pub after: Option<String>,
    pub limit: Option<usize>,
    pub order: Option<String>,
}

/// What `AppState` holds.
pub type SharedResponseStore = std::sync::Arc<dyn ResponseStore>;

/// Errors are fixed strings: a payload is never part of an error.
pub trait ResponseStore: Send + Sync {
    /// The transcript (input and output items) of a stored response of this `model`, for a follow-up request.
    fn transcript<'a>(&'a self, id: &'a str, model: &'a str) -> BoxFuture<'a, Option<Vec<Value>>>;

    /// The stored response object.
    fn response<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Option<Value>>;

    /// One page of the input items of a stored response: `None` when it is unknown, `Err` for a bad cursor.
    fn input_page<'a>(
        &'a self,
        id: &'a str,
        query: &'a InputItemsQuery,
    ) -> BoxFuture<'a, Option<Result<Value, &'static str>>>;

    /// Remember a finished response and, when the store is durable, commit it before returning.
    fn insert<'a>(
        &'a self,
        id: &'a str,
        model: &'a str,
        input: &'a Value,
        response: &'a Value,
    ) -> BoxFuture<'a, Result<(), &'static str>>;

    /// How many responses are kept.
    fn count(&self) -> BoxFuture<'_, usize>;

    /// Forget a response: `Ok(false)` when it was not there.
    fn delete<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<bool, &'static str>>;
}
