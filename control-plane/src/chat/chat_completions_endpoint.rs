//! The Chat Completions endpoint: parses the request, runs it through the native Responses handler, and converts the
//! native answer back, either as one `chat.completion` object or as a stream of `chat.completion.chunk` events
//! produced by the `Adapter`. Also builds the OpenAI-shaped error bodies.

use super::{
    AppState, Body, Context, Event, Events, Infallible, IntoResponse, Json, JsonRejection, MAX_EVENT, NativeEvents,
    Pin, Poll, Request, Response, State, StatusCode, Stream, Value, call, finish, identity, json, mpsc, responses,
    stream_response, to_bytes, usage,
};

/// The text of a message item is appended to `text`.
fn append_message_text(item: &Value, text: &mut String) {
    if item["type"] == "message"
        && let Some(parts) = item["content"].as_array()
    {
        for part in parts {
            if part["type"] == "output_text" {
                text.push_str(part["text"].as_str().unwrap_or(""));
            }
        }
    }
}

/// The message text and the tool calls of a native response, in output order.
fn collect_output(response: &Value) -> (String, Vec<Value>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    if let Some(items) = response["output"].as_array() {
        for item in items {
            if item["type"] == "function_call" {
                calls.push(call(item));
            }
            append_message_text(item, &mut text);
        }
    }
    (text, calls)
}

pub(super) fn completion(response: &Value) -> Value {
    let (text, calls) = collect_output(response);
    let content = if text.is_empty() && !calls.is_empty() { Value::Null } else { json!(text) };
    let mut message = json!({"role":"assistant","content":content,"refusal":null});
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    let mut value = identity(response, "chat.completion");
    value["choices"] = json!([{"index":0,"message":message,"finish_reason":finish(response),"logprobs":null}]);
    value["usage"] = usage(response);
    value
}
pub(super) fn error(status: StatusCode, code: &str, param: Option<&str>, message: &str) -> Response {
    let kind = if status.is_server_error() { "server_error" } else { "invalid_request_error" };
    let body = json!({"error":{"type":kind,"code":code,"param":param,"message":message}});
    (status, Json(body)).into_response()
}

/// An `error` response, boxed so that it can be the `Err` of a stage.
fn refuse(status: StatusCode, code: &str, param: Option<&str>, message: &str) -> Box<Response> {
    Box::new(error(status, code, param, message))
}

/// The chat request as a native request, with its sampling extensions, and whether to stream with usage.
fn parse_request(body: Result<Json<Value>, JsonRejection>) -> Result<(Value, bool, bool), Box<Response>> {
    let Json(body) = body.map_err(|e| refuse(e.status(), "invalid_json", None, &e.to_string()))?;
    // Sampling extensions (top_k, min_p, penalties, seed, ...) are validated once, by the native request.
    let (body, extensions) = crate::sampling::split_extensions(body);
    let request: Request = serde_json::from_value(body)
        .map_err(|e| refuse(StatusCode::BAD_REQUEST, "invalid_request", None, &e.to_string()))?;
    let (mut request, stream, include_usage) = request
        .into_responses()
        .map_err(|(p, m)| refuse(StatusCode::BAD_REQUEST, "unsupported_chat_feature", Some(p), m))?;
    for (key, value) in extensions {
        request[key] = value;
    }
    Ok((request, stream, include_usage))
}

/// The native response body as JSON, or the error the chat client gets instead.
async fn native_json(body: Body) -> Result<Value, Box<Response>> {
    let bytes = to_bytes(body, MAX_EVENT).await.map_err(|_| {
        refuse(
            StatusCode::BAD_GATEWAY,
            "response_too_large",
            None,
            "native response could not be read within the adapter limit",
        )
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|_| refuse(StatusCode::BAD_GATEWAY, "invalid_native_response", None, "native response was not JSON"))
}

/// A native refusal with the chat names of the parameters, keeping the `Retry-After` of the original.
fn refusal(status: StatusCode, mut value: Value, retry_after: Option<axum::http::HeaderValue>) -> Response {
    if let Some(param) = value["error"]["param"].as_str() {
        let mapped = match param {
            "input" => "messages",
            "max_output_tokens" => "max_completion_tokens",
            "text" => "response_format",
            p => p,
        };
        value["error"]["param"] = json!(mapped);
    }
    let mut refusal = (status, Json(value)).into_response();
    if let Some(retry_after) = retry_after {
        refusal.headers_mut().insert(axum::http::header::RETRY_AFTER, retry_after);
    }
    refusal
}

pub async fn create(State(state): State<AppState>, body: Result<Json<Value>, JsonRejection>) -> Response {
    let (request, stream, include_usage) = match parse_request(body) {
        Ok(parsed) => parsed,
        Err(response) => return *response,
    };
    let response = responses::create(State(state), Ok(Json(request))).await;
    if stream && response.status().is_success() {
        return stream_response(response.into_body(), include_usage);
    }
    let status = response.status();
    // a refusal that tells the client when to come back (503 memory_pressure) keeps its Retry-After through the
    // re-wrapping below
    let retry_after = response.headers().get(axum::http::header::RETRY_AFTER).cloned();
    let value = match native_json(response.into_body()).await {
        Ok(value) => value,
        Err(response) => return *response,
    };
    if !status.is_success() {
        return refusal(status, value, retry_after);
    }
    Json(completion(&value)).into_response()
}
impl Stream for Events {
    type Item = Result<Event, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|v| v.map(Ok))
    }
}
pub(super) async fn send(sender: &mpsc::Sender<Event>, value: Value) -> Result<(), &'static str> {
    sender.send(Event::default().data(value.to_string())).await.map_err(|_| "client disconnected")
}
pub(super) fn chunk(base: &Value, delta: Value, reason: Value, include_usage: bool) -> Value {
    let mut v = base.clone();
    v["choices"] = json!([{"index":0,"delta":delta,"finish_reason":reason,"logprobs":null}]);
    if include_usage {
        v["usage"] = Value::Null;
    }
    v
}
/// The chat chunks of one native stream, and what they need to remember between events.
struct Adapter<'a> {
    sender: &'a mpsc::Sender<Event>,
    include_usage: bool,
    base: Option<Value>,
    calls: i32,
    in_progress_seen: bool,
}

impl Adapter<'_> {
    fn base(&self) -> Result<&Value, &'static str> {
        self.base.as_ref().ok_or("missing stream identity")
    }

    async fn push(&self, base: &Value, delta: Value, reason: Value) -> Result<(), &'static str> {
        send(self.sender, chunk(base, delta, reason, self.include_usage)).await
    }

    async fn done_marker(&self) -> Result<(), &'static str> {
        self.sender.send(Event::default().data("[DONE]")).await.map_err(|_| "client disconnected")
    }

    async fn created(&mut self, event: &Value) -> Result<(), &'static str> {
        let value = identity(&event["response"], "chat.completion.chunk");
        let delta = json!({"role":"assistant","content":""});
        self.push(&value, delta, Value::Null).await?;
        self.base = Some(value);
        Ok(())
    }

    /// The native stream says `response.in_progress` again while it is silent: a chunk with an empty delta. The first
    /// one only opens the stream.
    async fn still_in_progress(&mut self) -> Result<(), &'static str> {
        if std::mem::replace(&mut self.in_progress_seen, true) {
            self.push(self.base()?, json!({}), Value::Null).await?;
        }
        Ok(())
    }

    async fn text_delta(&self, event: &Value) -> Result<(), &'static str> {
        let delta = json!({"content":event["delta"]});
        self.push(self.base()?, delta, Value::Null).await
    }

    async fn tool_call(&mut self, event: &Value) -> Result<(), &'static str> {
        let mut item = call(&event["item"]);
        item["index"] = json!(self.calls);
        self.calls += 1;
        let delta = json!({"tool_calls":[item]});
        self.push(self.base()?, delta, Value::Null).await
    }

    /// The finish chunk, the usage chunk when asked for, and the end marker.
    async fn completed(&self, event: &Value) -> Result<(), &'static str> {
        let base = self.base()?;
        self.push(base, json!({}), json!(finish(&event["response"]))).await?;
        if self.include_usage {
            let mut v = base.clone();
            v["choices"] = json!([]);
            v["usage"] = usage(&event["response"]);
            send(self.sender, v).await?;
        }
        self.done_marker().await
    }

    async fn failed(&self, event: &Value) -> Result<(), &'static str> {
        send(self.sender, json!({"error":event["response"]["error"]})).await?;
        self.done_marker().await
    }

    /// One native event; `true` when the stream is over.
    async fn on_event(&mut self, event: &Value) -> Result<bool, &'static str> {
        match event["type"].as_str() {
            Some("response.created") => self.created(event).await.map(|()| false),
            Some("response.in_progress") => self.still_in_progress().await.map(|()| false),
            Some("response.output_text.delta") => self.text_delta(event).await.map(|()| false),
            Some("response.output_item.done") if event["item"]["type"] == "function_call" => {
                self.tool_call(event).await.map(|()| false)
            }
            Some("response.completed" | "response.incomplete") => self.completed(event).await.map(|()| true),
            Some("response.failed") => self.failed(event).await.map(|()| true),
            _ => Ok(false),
        }
    }
}

pub(super) async fn adapt(
    body: &mut Body,
    sender: &mpsc::Sender<Event>,
    include_usage: bool,
) -> Result<(), &'static str> {
    let mut reader = NativeEvents::new(body);
    let mut adapter = Adapter { sender, include_usage, base: None, calls: 0, in_progress_seen: false };
    loop {
        let event = tokio::select! { _=sender.closed()=>return Ok(()), event=reader.next()=>event? };
        if adapter.on_event(&event).await? {
            return Ok(());
        }
    }
}
