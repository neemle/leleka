//! The Messages route layers and error envelope, the handler of `POST /v1/messages` and the stream of its events.

use super::{
    AppState, Context, Event, Events, HttpRequest, Infallible, IntoResponse, Json, JsonRejection, MAX_EVENT, Next, Pin,
    Poll, Request, Response, State, StatusCode, Stream, Value, header, json, message, mpsc, responses, stream_response,
    to_bytes,
};
#[cfg(test)]
use super::Block;
pub(crate) fn error_value(status: StatusCode, message: &str) -> Value {
    leleka_gateway_domain::messages::error_value(status.as_u16(), message)
}

pub(super) fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(error_value(status, message))).into_response()
}
/// This wraps route admission and extraction errors, so they share the Messages envelope.
pub async fn protocol(request: HttpRequest, next: Next) -> Response {
    if let Some(rejected) = reject_headers(&request) {
        return rejected;
    }
    let response = next.run(request).await;
    if response.status().is_success() {
        return response;
    }
    rewrap_failure(response).await
}

fn reject_headers(request: &HttpRequest) -> Option<Response> {
    let versions: Vec<_> = request
        .headers()
        .get_all("anthropic-version")
        .iter()
        .collect();
    if versions.len() != 1 || versions[0] != "2023-06-01" {
        return Some(error(
            StatusCode::BAD_REQUEST,
            "anthropic-version must be 2023-06-01",
        ));
    }
    if request.headers().contains_key("anthropic-beta") {
        return Some(error(
            StatusCode::BAD_REQUEST,
            "anthropic-beta features are not supported",
        ));
    }
    None
}

/// A failed route response in the Messages envelope, keeping the headers a client acts on.
async fn rewrap_failure(response: Response) -> Response {
    let status = response.status();
    let preserved: Vec<_> = [header::ALLOW, header::RETRY_AFTER, header::WWW_AUTHENTICATE]
        .into_iter()
        .filter_map(|name| {
            response
                .headers()
                .get(&name)
                .cloned()
                .map(|value| (name, value))
        })
        .collect();
    let bytes = to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap_or_default();
    let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let message = value["error"]["message"]
        .as_str()
        .unwrap_or("Request failed");
    let mut result = error(status, message);
    for (name, value) in preserved {
        result.headers_mut().insert(name, value);
    }
    result
}

pub async fn create(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let (r, stream) = match native_request(body) {
        Ok(v) => v,
        Err(rejected) => return *rejected,
    };
    let response = responses::create(State(state), Ok(Json(r))).await;
    if !response.status().is_success() {
        return response;
    }
    if stream {
        return stream_response(response.into_body());
    }
    buffered_message(response).await
}

/// The Responses request for a Messages body, and whether the client asked for a stream.
fn native_request(
    body: Result<Json<Value>, JsonRejection>,
) -> Result<(Value, bool), Box<Response>> {
    let Json(value) = match body {
        Ok(v) => v,
        Err(e) => return Err(Box::new(error(e.status(), &e.to_string()))),
    };
    // Anthropic's own top_k plus the Original server's extensions go to the native request as written.
    let (value, extensions) = crate::sampling::split_extensions(value);
    let r: Request = match serde_json::from_value(value) {
        Ok(r) => r,
        Err(e) => return Err(Box::new(error(StatusCode::BAD_REQUEST, &e.to_string()))),
    };
    let (mut r, stream) = match r.into_responses() {
        Ok(r) => r,
        Err(e) => return Err(Box::new(error(StatusCode::BAD_REQUEST, &e))),
    };
    for (key, value) in extensions {
        r[key] = value;
    }
    Ok((r, stream))
}

async fn buffered_message(response: Response) -> Response {
    let bytes = match to_bytes(response.into_body(), MAX_EVENT).await {
        Ok(v) => v,
        Err(_) => {
            return error(
                StatusCode::BAD_GATEWAY,
                "native response exceeds adapter limit",
            );
        }
    };
    let value: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "invalid native response"),
    };
    match message(&value, false) {
        Ok(v) => Json(v).into_response(),
        Err(e) => error(StatusCode::BAD_GATEWAY, e),
    }
}
impl Stream for Events {
    type Item = Result<Event, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|v| v.map(Ok))
    }
}
pub(super) async fn send(sender: &mpsc::Sender<Event>, value: Value) -> Result<(), &'static str> {
    let kind = value["type"].as_str().ok_or("missing event type")?;
    sender
        .send(Event::default().event(kind).data(value.to_string()))
        .await
        .map_err(|_| "client disconnected")
}
pub(super) async fn close_text(
    sender: &mpsc::Sender<Event>,
    active: &mut bool,
    index: &mut usize,
) -> Result<(), &'static str> {
    if *active {
        send(sender, json!({"type":"content_block_stop","index":*index})).await?;
        *active = false;
        *index += 1;
    }
    Ok(())
}
