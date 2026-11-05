//! Request intake: the body read as traced JSON, and the decode, validation and model check of a create request.

#[allow(unused_imports)]
use super::*;

impl<S: Send + Sync> axum::extract::FromRequest<S> for TracedJson {
    type Rejection = JsonRejection;

    async fn from_request(
        request: axum::extract::Request,
        state: &S,
    ) -> Result<Self, Self::Rejection> {
        let _span = crate::stage_trace::span("http_body_json");
        Json::<Value>::from_request(request, state).await.map(Self)
    }
}

pub(super) fn parse_request(
    state: &AppState,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<CreateRequest, Box<Response>> {
    let Json(body) = match body {
        Ok(body) => body,
        Err(error) => {
            return Err(Box::new(api_error(
                error.status(),
                "invalid_request_error",
                "invalid_json",
                None,
                &error.to_string(),
            )));
        }
    };
    let decode = crate::stage_trace::span("request_decode");
    let request: CreateRequest = match serde_json::from_value(body) {
        Ok(request) => request,
        Err(error) => {
            return Err(Box::new(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                None,
                &error.to_string(),
            )));
        }
    };
    drop(decode);
    let validated = crate::stage_trace::time("request_validate", || request.validate());
    if let Err((param, message)) = validated {
        return Err(Box::new(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            Some(param),
            message,
        )));
    }
    if state.model.name.as_ref().is_some_and(|model| {
        model != &request.model && !state.model.aliases.contains(&request.model)
    }) {
        return Err(Box::new(api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            Some("model"),
            "the requested model is not served by this runtime",
        )));
    }
    Ok(request)
}
