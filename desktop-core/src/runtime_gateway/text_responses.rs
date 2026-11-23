//! The `/v1/responses` text path of the runtime gateway: opens a generation on the ready member and answers it as a
//! Responses JSON object or as the event stream (`Trace` numbers the events and keeps the one-terminal rule). Requests
//! that declare tools are handed to the tool path.
// The error value is the finished HTTP response: it is returned as it is, so it is large by design.
#![allow(clippy::result_large_err)]

use crate::clock::{Clock, RuntimeClock};
use super::{
    Body, Bytes, Duration, HeaderMap, IntoResponse, Json, Registry, Response, RuntimeClient, RuntimeGeneration, State,
    StatusCode, Trace, Value, error, json, proto, render, tool_responses,
};

pub(super) fn response_value(
    id: &str,
    model: &str,
    text: &str,
    status: &str,
    usage: &proto::Usage,
) -> Value {
    let created_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |v| v.as_secs());
    json!({
        "id":id, "object":"response", "created_at":created_at,
        "model":model, "status":status,
        "output":[{
            "id":format!("msg_{id}"),
            "type":"message",
            "role":"assistant",
            "status":status,
            "content":[{"type":"output_text","text":text,"annotations":[]}]
        }],
        "usage":{
            "input_tokens":usage.input_tokens,
            "output_tokens":usage.output_tokens,
            "total_tokens":usage.input_tokens.saturating_add(usage.output_tokens),
            "input_tokens_details":{"cached_tokens":usage.reused_input_tokens}
        },
        "error":null,
        "incomplete_details":if status=="incomplete"{json!({"reason":"max_output_tokens"})}else{Value::Null}
    })
}
impl Trace {
    pub(super) fn beginning(&mut self) -> Vec<Bytes> {
        let mut initial = response_value(&self.id, &self.model, "", "in_progress", &self.usage);
        initial["output"] = json!([]);
        initial["usage"] = Value::Null;
        let item_id = format!("msg_{}", self.id);
        let item = json!({"id":item_id,"type":"message","role":"assistant","status":"in_progress","content":[]});
        let part = json!({"type":"output_text","text":"","annotations":[]});
        vec![
            self.event("response.created", json!({"response":initial})),
            self.event("response.in_progress", json!({"response":initial})),
            self.event(
                "response.output_item.added",
                json!({"output_index":0,"item":item}),
            ),
            self.event(
                "response.content_part.added",
                json!({"item_id":item_id,"output_index":0,"content_index":0,"part":part}),
            ),
        ]
    }
    pub(super) fn interrupted(&mut self) -> Bytes {
        let mut failed = response_value(&self.id, &self.model, &self.text, "failed", &self.usage);
        failed["error"] = json!({"code":"runtime_interrupted","message":"runtime_interrupted"});
        self.event("response.failed", json!({"response":failed}))
    }
    pub(super) fn event(&mut self, kind: &str, mut value: Value) -> Bytes {
        value["type"] = json!(kind);
        value["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        Bytes::from(format!("event: {kind}\ndata: {value}\n\n"))
    }
    pub(super) fn frame(
        &mut self,
        frame: proto::GenerationFrame,
    ) -> Result<Vec<Bytes>, &'static str> {
        match frame.payload.ok_or("missing_payload")? {
            proto::generation_frame::Payload::Accepted(_) => Ok(Vec::new()),
            proto::generation_frame::Payload::Text(delta) => self.text_delta(delta.text),
            proto::generation_frame::Payload::Usage(usage) => {
                self.usage = usage;
                Ok(Vec::new())
            }
            proto::generation_frame::Payload::Tool(_) => Err("unadvertised_tool_output"),
            proto::generation_frame::Payload::Terminal(terminal) => self.terminal(terminal),
        }
    }
    fn text_delta(&mut self, delta: String) -> Result<Vec<Bytes>, &'static str> {
        if self.text.len() + delta.len() > 8 * 1024 * 1024 {
            return Err("response_limit");
        }
        self.text.push_str(&delta);
        let item_id = format!("msg_{}", self.id);
        Ok(vec![self.event(
            "response.output_text.delta",
            json!({"item_id":item_id,"output_index":0,"content_index":0,"delta":delta}),
        )])
    }
    fn terminal(&mut self, terminal: proto::Terminal) -> Result<Vec<Bytes>, &'static str> {
        if terminal.state == 1 && !matches!(terminal.reason.as_str(), "stop" | "length") {
            return Err("unadvertised_finish_reason");
        }
        if let Some(usage) = terminal.usage {
            self.usage = usage;
        }
        let status = match terminal.state {
            1 if terminal.reason == "length" => "incomplete",
            1 => "completed",
            _ => "failed",
        };
        let mut value = response_value(&self.id, &self.model, &self.text, status, &self.usage);
        if status == "failed" {
            value["error"] = json!({"code":"runtime_interrupted","message":"runtime_interrupted"});
        }
        Ok(self.terminal_events(status, value))
    }
    fn terminal_events(&mut self, status: &str, value: Value) -> Vec<Bytes> {
        let mut events = Vec::new();
        if status != "failed" {
            events.extend(self.completion_events(value["output"][0].clone()));
        }
        events.push(self.event(&format!("response.{status}"), json!({"response":value})));
        events
    }
    fn completion_events(&mut self, item: Value) -> Vec<Bytes> {
        let item_id = format!("msg_{}", self.id);
        let part = json!({"type":"output_text","text":self.text,"annotations":[]});
        vec![
            self.event(
                "response.output_text.done",
                json!({"item_id":item_id,"output_index":0,"content_index":0,"text":self.text}),
            ),
            self.event(
                "response.content_part.done",
                json!({"item_id":item_id,"output_index":0,"content_index":0,"part":part}),
            ),
            self.event(
                "response.output_item.done",
                json!({"output_index":0,"item":item}),
            ),
        ]
    }
}
pub(super) async fn accepted(
    client: &mut RuntimeClient,
    request: proto::GenerateRequest,
) -> Result<RuntimeGeneration, tonic::Status> {
    let deadline = RuntimeClock.now() + Duration::from_secs(2);
    for attempt in 0..3 {
        let result = tokio::time::timeout_at(deadline, client.generate(request.clone()))
            .await
            .map_err(|_| tonic::Status::deadline_exceeded("dispatch_outcome_unknown"))?;
        match result {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                let safe = e
                    .metadata()
                    .get("x-leleka-accepted")
                    .and_then(|v| v.to_str().ok())
                    == Some("false")
                    && matches!(
                        e.code(),
                        tonic::Code::ResourceExhausted | tonic::Code::Unavailable
                    );
                if !safe || attempt == 2 {
                    return Err(e);
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
    Err(tonic::Status::unavailable("dispatch_refused"))
}
pub(super) async fn responses(State(r): State<Registry>, h: HeaderMap, body: Bytes) -> Response {
    if !r.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST, "invalid_json"),
    };
    let Some(model) = v.get("model").and_then(Value::as_str) else {
        return error(StatusCode::BAD_REQUEST, "model_required");
    };
    let Some(index) = r.0.peers.iter().position(|p| p.config.id == model) else {
        return match &r.0.fallback {
            Some(g) => g.dispatch(h, body).await,
            None => error(StatusCode::NOT_FOUND, "unknown_model"),
        };
    };
    if r.0.experimental_native_tools && needs_tool_adapter(&v) {
        return tool_responses(r, index, v).await;
    }
    let (stream, trace) = match open_generation(&r, index, model, &v).await {
        Ok(opened) => opened,
        Err(response) => return response,
    };
    if v.get("stream") == Some(&Value::Bool(true)) {
        text_event_stream(trace, stream)
    } else {
        text_json(trace, stream).await
    }
}

/// Renders the request, dispatches it to the runtime member and starts the trace of its response.
async fn open_generation(
    r: &Registry,
    index: usize,
    model: &str,
    v: &Value,
) -> Result<(RuntimeGeneration, Trace), Response> {
    let (prompt, cap, sampling) = render(v).map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    let (mut client, epoch, loaded) = ready_member(r, index).await?;
    let request_id = uuid::Uuid::new_v4().to_string();
    let mut generate = proto::GenerateRequest {
        request_id: request_id.clone(),
        expected_epoch: epoch,
        handle: loaded.handle,
        prompt,
        max_output_tokens: cap,
        ..Default::default()
    };
    crate::runtime_sampling::apply(&mut generate, &sampling);
    let stream = accepted(&mut client, generate)
        .await
        .map_err(|_| error(StatusCode::BAD_GATEWAY, "runtime_dispatch_failed"))?;
    let trace = Trace {
        id: format!("resp_{}", request_id.replace('-', "")),
        model: model.to_owned(),
        text: String::new(),
        usage: proto::Usage::default(),
        sequence: 0,
    };
    Ok((stream, trace))
}

/// The member's client, its epoch and the model it has loaded; a refusal response when it is not ready.
pub(super) async fn ready_member(
    r: &Registry,
    index: usize,
) -> Result<(RuntimeClient, String, proto::LoadedModel), Response> {
    let Some((client, snapshot)) = r.observe(index).await else {
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "runtime_unavailable",
        ));
    };
    let Some(loaded) = snapshot.loaded.filter(|_| snapshot.model_ready) else {
        return Err(error(StatusCode::SERVICE_UNAVAILABLE, "model_not_ready"));
    };
    Ok((client, snapshot.epoch, loaded))
}

/// Feeds one runtime frame to the trace: the events to send and whether the stream ends here.
fn relay_frame(trace: &mut Trace, frame: proto::GenerationFrame) -> (Vec<Bytes>, bool) {
    let terminal = matches!(
        frame.payload,
        Some(proto::generation_frame::Payload::Terminal(_))
    );
    match trace.frame(frame) {
        Ok(events) => (events, terminal),
        Err(_) => (vec![trace.interrupted()], true),
    }
}

fn text_event_stream(mut trace: Trace, mut stream: RuntimeGeneration) -> Response {
    let output = async_stream::stream! {
        for event in trace.beginning() { yield Ok::<Bytes, std::io::Error>(event); }
        loop {
            match tokio::time::timeout(Duration::from_secs(3600), stream.message()).await {
                Ok(Ok(Some(frame))) => {
                    let (events, stop) = relay_frame(&mut trace, frame);
                    for event in events { yield Ok(event); }
                    if stop { break; }
                },
                _ => { yield Ok(trace.interrupted()); break; }
            }
        }
    };
    event_stream_response(Body::from_stream(output))
}

/// A response that carries server-sent events and is never cached.
pub(super) fn event_stream_response(body: Body) -> Response {
    let mut response = body.into_response();
    response
        .headers_mut()
        .insert("content-type", "text/event-stream".parse().unwrap());
    response
        .headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    response
}

/// Reads the stream to its end; the terminal frame, if one arrived, or the error response for a broken stream.
async fn collect_terminal(
    trace: &mut Trace,
    stream: &mut RuntimeGeneration,
) -> Result<Option<proto::Terminal>, Response> {
    let mut terminal = None;
    loop {
        match tokio::time::timeout(Duration::from_secs(3600), stream.message()).await {
            Ok(Ok(Some(frame))) => {
                if let Some(proto::generation_frame::Payload::Terminal(t)) = &frame.payload {
                    terminal = Some(t.clone());
                }
                if trace.frame(frame).is_err() {
                    return Err(error(StatusCode::BAD_GATEWAY, "runtime_protocol_failed"));
                }
            }
            Ok(Ok(None)) => break,
            _ => return Err(error(StatusCode::BAD_GATEWAY, "runtime_interrupted")),
        }
    }
    Ok(terminal)
}

async fn text_json(mut trace: Trace, mut stream: RuntimeGeneration) -> Response {
    let terminal = match collect_terminal(&mut trace, &mut stream).await {
        Ok(terminal) => terminal,
        Err(response) => return response,
    };
    let Some(t) = terminal else {
        return error(StatusCode::BAD_GATEWAY, "runtime_missing_terminal");
    };
    if t.state != 1 {
        return error(StatusCode::BAD_GATEWAY, "runtime_generation_failed");
    }
    let status = if t.reason == "length" {
        "incomplete"
    } else {
        "completed"
    };
    Json(response_value(
        &trace.id,
        &trace.model,
        &trace.text,
        status,
        &trace.usage,
    ))
    .into_response()
}

pub(super) fn needs_tool_adapter(value: &Value) -> bool {
    value
        .get("tools")
        .is_some_and(|tools| !tools.as_array().is_some_and(Vec::is_empty))
        || value.get("tool_choice").is_some()
        || value.get("parallel_tool_calls").is_some()
        || value
            .get("input")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    matches!(
                        item.get("type").and_then(Value::as_str),
                        Some(
                            "function_call"
                                | "function_call_output"
                                | "custom_tool_call"
                                | "custom_tool_call_output"
                        )
                    )
                })
            })
}
