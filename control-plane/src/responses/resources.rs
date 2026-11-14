//! The stored-response routes: retrieve, list input items and delete.

use super::{
    AppState, InputItemsQuery, IntoResponse, Json, Path, RawQuery, Response, State, StatusCode, api_error, json,
    resource_not_found,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

pub(super) fn resource_query_error(query: Option<String>) -> Option<Response> {
    query.filter(|value| !value.is_empty()).map(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_query",
            None,
            "stored response query options and stream resumption are not supported",
        )
    })
}

pub async fn retrieve(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    if let Some(error) = resource_query_error(query) {
        return error;
    }
    match state.services.responses.response(&id).await {
        Some(response) => Json(response).into_response(),
        None => resource_not_found(),
    }
}

pub async fn input_items(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    let invalid = |message| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_input_items_query",
            None,
            message,
        )
    };
    let options = match InputItemsQuery::parse(query.as_deref()) {
        Ok(options) => options,
        Err(message) => return invalid(message),
    };
    match state.services.responses.input_page(&id, &options).await {
        None => resource_not_found(),
        Some(Ok(page)) => Json(page).into_response(),
        Some(Err(message)) => invalid(message),
    }
}

pub async fn delete(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    if let Some(error) = resource_query_error(query) {
        return error;
    }
    match state.services.responses.delete(&id).await {
        Ok(true) => (),
        Ok(false) => return resource_not_found(),
        Err(_) => {
            return api_error(
                StatusCode::INSUFFICIENT_STORAGE,
                "server_error",
                "response_storage_failed",
                None,
                "cannot commit response deletion; inspect storage and restart",
            );
        }
    }
    Json(json!({"id":id,"object":"response.deleted","deleted":true})).into_response()
}
