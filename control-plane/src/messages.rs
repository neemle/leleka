//! Stateless Anthropic Messages text/client-tool adapter. No remote model service.
use crate::{
    app::AppState,
    native_events::{MAX_EVENT, NativeEvents},
    responses,
};
use axum::{
    Json,
    body::{Body, to_bytes},
    extract::{Request as HttpRequest, State, rejection::JsonRejection},
    http::{StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response, Sse, sse::Event},
};
use futures_core::Stream;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::mpsc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    max_tokens: u32,
    messages: Vec<Message>,
    system: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Vec<Tool>,
    tool_choice: Option<Choice>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    thinking: Option<Value>,
    stop_sequences: Option<Vec<String>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CountRequest {
    model: String,
    messages: Vec<Message>,
    system: Option<Value>,
    #[serde(default)]
    tools: Vec<Tool>,
    tool_choice: Option<Choice>,
    thinking: Option<Value>,
}
impl CountRequest {
    fn into_responses(self) -> Result<Value, String> {
        // Use the serving converter, including its exact tool/history validation.
        // This output limit is only for native request validation; no GEN is sent.
        Request {
            model: self.model,
            max_tokens: 1,
            messages: self.messages,
            system: self.system,
            stream: false,
            tools: self.tools,
            tool_choice: self.tool_choice,
            temperature: None,
            top_p: None,
            thinking: self.thinking,
            stop_sequences: None,
        }
        .into_responses()
        .map(|(value, _)| value)
    }
}

pub async fn count_tokens(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let value = match body {
        Ok(Json(value)) => value,
        Err(e) => return error(e.status(), &e.body_text()),
    };
    let request: CountRequest = match serde_json::from_value(value) {
        Ok(request) => request,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let native = match request.into_responses() {
        Ok(value) => value,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e),
    };
    let response = responses::count_input_tokens(State(state), Ok(Json(native))).await;
    if !response.status().is_success() {
        return response; // Route middleware normalizes native errors.
    }
    let bytes = to_bytes(response.into_body(), 1024).await;
    if let Ok(bytes) = bytes
        && let Ok(value) = serde_json::from_slice::<Value>(&bytes)
        && let Some(count) = value["input_tokens"].as_u64()
    {
        return Json(json!({"input_tokens":count})).into_response();
    }
    error(StatusCode::BAD_GATEWAY, "invalid native token count")
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Value,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tool {
    name: String,
    description: Option<String>,
    input_schema: Value,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice {
    #[serde(rename = "type")]
    kind: String,
    name: Option<String>,
    disable_parallel_tool_use: Option<bool>,
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Block {
    Text {
        text: String,
    },
    /// `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}` or a `url` source.
    Image {
        source: Value,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default = "empty_tool_result")]
        content: Value,
        is_error: Option<bool>,
    },
}
/// A text block or a picture's source, in a user turn.
enum Piece {
    Text(String),
    Image(String),
}
fn empty_tool_result() -> Value {
    Value::String(String::new())
}
fn blocks(value: Value) -> Result<Vec<Block>, String> {
    match value {
        Value::String(text) => Ok(vec![Block::Text { text }]),
        Value::Array(items) => items
            .into_iter()
            .map(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
            .collect(),
        _ => Err("content must be a text string or supported blocks".into()),
    }
}
fn text_only(value: Value) -> Result<String, String> {
    let mut text = Vec::new();
    for block in blocks(value)? {
        match block {
            Block::Text { text: t } => text.push(t),
            _ => return Err("only text blocks are supported here".into()),
        }
    }
    Ok(text.join("\n"))
}
impl Request {
    fn into_responses(self) -> Result<(Value, bool), String> {
        if self
            .thinking
            .is_some_and(|v| v != json!({"type":"disabled"}))
        {
            return Err("only disabled thinking is supported".into());
        }
        if self.stop_sequences.is_some_and(|s| !s.is_empty()) {
            return Err("custom stop_sequences are not supported".into());
        }
        if self.messages.first().is_some_and(|m| m.role != "user")
            || self.messages.last().is_some_and(|m| m.role != "user")
        {
            return Err("this subset requires first and last user messages; assistant prefill is unsupported".into());
        }
        let mut turns: Vec<(String, Vec<Block>)> = Vec::new();
        for message in self.messages {
            if !matches!(message.role.as_str(), "user" | "assistant") {
                return Err("messages role must be user or assistant; use top-level system".into());
            }
            let parts = blocks(message.content)?;
            if parts.is_empty() {
                return Err("message content must not be empty".into());
            }
            if let Some((role, previous)) = turns.last_mut()
                && *role == message.role
            {
                previous.extend(parts);
            } else {
                turns.push((message.role, parts));
            }
        }
        let mut input = Vec::new();
        for (role, parts) in turns {
            // Text and pictures of the turn in the order they came; a picture-free run is one text message.
            let mut run: Vec<Piece> = Vec::new();
            let flush = |run: &mut Vec<Piece>, input: &mut Vec<Value>| {
                if run.is_empty() {
                    return;
                }
                if run.iter().any(|piece| matches!(piece, Piece::Image(_))) {
                    // serve/frontend.py `_parts_of`: the items in order, no separator.
                    let content: Vec<Value> = run
                        .drain(..)
                        .map(|piece| match piece {
                            Piece::Text(text) => json!({"type":"input_text","text":text}),
                            Piece::Image(source) => {
                                json!({"type":"input_image","image_url":source})
                            }
                        })
                        .collect();
                    input.push(json!({"role":role,"content":content}));
                } else {
                    let text: Vec<String> = run
                        .drain(..)
                        .filter_map(|piece| match piece {
                            Piece::Text(text) => Some(text),
                            Piece::Image(_) => None,
                        })
                        .collect();
                    input.push(json!({"role":role,"content":text.join("\n")}));
                }
            };
            for part in parts {
                match part {
                    Block::Text { text: t } => run.push(Piece::Text(t)),
                    Block::Image { source } if role == "user" => {
                        run.push(Piece::Image(leleka_serving_policy::vision::image_source(
                            &json!({"type":"image","source":source}),
                        )));
                    }
                    Block::ToolUse {
                        id,
                        name,
                        input: arguments,
                    } if role == "assistant" => {
                        flush(&mut run, &mut input);
                        if !arguments.is_object() {
                            return Err("tool_use.input must be an object".into());
                        }
                        input.push(json!({"type":"function_call","call_id":id,"name":name,"arguments":arguments.to_string()}));
                    }
                    Block::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } if role == "user" => {
                        flush(&mut run, &mut input);
                        let text = text_only(content)?;
                        // The local template has text tool outputs, not a separate error bit.
                        // Keep the bit and exact normalized content together in the tool role, as
                        // `{"content":...,"is_error":true}`: sorted keys, the oracle's bytes
                        // (`scripts/smoke-messages.py`), whatever serde_json's `preserve_order` says.
                        let output = if is_error == Some(true) {
                            crate::json_order::error_result_text(&text)
                        } else {
                            text
                        };
                        input.push(json!({"type":"function_call_output","call_id":tool_use_id,"output":output}));
                    }
                    Block::Image { .. } => {
                        return Err("images belong to user messages".into());
                    }
                    _ => {
                        return Err(
                            "tool_use belongs to assistant; tool_result belongs to user".into()
                        );
                    }
                }
            }
            flush(&mut run, &mut input);
        }
        let tools: Vec<_> = self
            .tools
            .into_iter()
            .map(|t| {
                let mut v = json!({"type":"function","name":t.name,"parameters":t.input_schema});
                if let Some(description) = t.description {
                    v["description"] = json!(description);
                }
                v
            })
            .collect();
        let mut r = json!({"model":self.model,"input":input,"max_output_tokens":self.max_tokens,"stream":self.stream,"store":false,"reasoning":{"effort":"none"},"tools":tools});
        if let Some(choice) = self.tool_choice {
            r["tool_choice"] = match choice.kind.as_str() {
                "auto" | "none" | "any" if choice.name.is_none() => {
                    json!(if choice.kind == "any" {
                        "required"
                    } else {
                        &choice.kind
                    })
                }
                "tool" => {
                    json!({"type":"function","name":choice.name.ok_or("tool choice requires name")?})
                }
                _ => return Err("unsupported tool_choice".into()),
            };
            if let Some(disabled) = choice.disable_parallel_tool_use {
                r["parallel_tool_calls"] = json!(!disabled);
            }
        }
        if let Some(system) = self.system {
            r["instructions"] = json!(text_only(system)?);
        }
        if let Some(v) = self.temperature {
            if !(0.0..=1.0).contains(&v) {
                return Err("temperature must be in 0..1".into());
            }
            r["temperature"] = json!(v);
        }
        if let Some(v) = self.top_p {
            r["top_p"] = json!(v);
        }
        Ok((r, self.stream))
    }
}
fn error_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        500..=599 => "api_error",
        _ => "invalid_request_error",
    }
}
pub(crate) fn error_value(status: StatusCode, message: &str) -> Value {
    json!({"type":"error","error":{"type":error_type(status),"message":message}})
}
fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(error_value(status, message))).into_response()
}
/// This wraps route admission and extraction errors, so they share the Messages envelope.
pub async fn protocol(request: HttpRequest, next: Next) -> Response {
    let versions: Vec<_> = request
        .headers()
        .get_all("anthropic-version")
        .iter()
        .collect();
    if versions.len() != 1 || versions[0] != "2023-06-01" {
        return error(
            StatusCode::BAD_REQUEST,
            "anthropic-version must be 2023-06-01",
        );
    }
    if request.headers().contains_key("anthropic-beta") {
        return error(
            StatusCode::BAD_REQUEST,
            "anthropic-beta features are not supported",
        );
    }
    let response = next.run(request).await;
    if response.status().is_success() {
        return response;
    }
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
fn usage(r: &Value) -> Value {
    let u = &r["usage"];
    let cached = u["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    json!({"input_tokens":u["input_tokens"].as_u64().unwrap_or(0).saturating_sub(cached),"output_tokens":u["output_tokens"].as_u64().unwrap_or(0),"cache_read_input_tokens":cached,"cache_creation_input_tokens":0})
}
fn stop(r: &Value) -> &'static str {
    if r["status"] == "incomplete" {
        "max_tokens"
    } else if r["output"]
        .as_array()
        .is_some_and(|a| a.iter().any(|i| i["type"] == "function_call"))
    {
        "tool_use"
    } else {
        "end_turn"
    }
}
fn tool(item: &Value) -> Result<Value, &'static str> {
    let input: Value = serde_json::from_str(
        item["arguments"]
            .as_str()
            .ok_or("missing native tool arguments")?,
    )
    .map_err(|_| "invalid native tool arguments")?;
    if !input.is_object() {
        return Err("native tool input must be an object");
    }
    Ok(json!({"type":"tool_use","id":item["call_id"],"name":item["name"],"input":input}))
}
fn message(r: &Value, initial: bool) -> Result<Value, &'static str> {
    let mut content = Vec::new();
    if !initial && let Some(items) = r["output"].as_array() {
        for item in items {
            if item["type"] == "function_call" {
                content.push(tool(item)?);
            }
            if item["type"] == "message"
                && let Some(parts) = item["content"].as_array()
            {
                for p in parts {
                    if p["type"] == "output_text" {
                        content.push(json!({"type":"text","text":p["text"]}));
                    }
                }
            }
        }
    }
    Ok(
        json!({"id":format!("msg_{}",r["id"].as_str().unwrap_or("unknown")),"type":"message","role":"assistant","model":r["model"],"content":content,"stop_reason":if initial{Value::Null}else{json!(stop(r))},"stop_sequence":null,"usage":usage(r)}),
    )
}
pub async fn create(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(value) = match body {
        Ok(v) => v,
        Err(e) => return error(e.status(), &e.to_string()),
    };
    // Anthropic's own top_k plus the Original server's extensions go to the native request as written.
    let (value, extensions) = crate::sampling::split_extensions(value);
    let r: Request = match serde_json::from_value(value) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let (mut r, stream) = match r.into_responses() {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e),
    };
    for (key, value) in extensions {
        r[key] = value;
    }
    let response = responses::create(State(state), Ok(Json(r))).await;
    if !response.status().is_success() {
        return response;
    }
    if stream {
        return stream_response(response.into_body());
    }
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
struct Events(mpsc::Receiver<Event>);
impl Stream for Events {
    type Item = Result<Event, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|v| v.map(Ok))
    }
}
async fn send(sender: &mpsc::Sender<Event>, value: Value) -> Result<(), &'static str> {
    let kind = value["type"].as_str().ok_or("missing event type")?;
    sender
        .send(Event::default().event(kind).data(value.to_string()))
        .await
        .map_err(|_| "client disconnected")
}
async fn close_text(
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
async fn adapt(body: &mut Body, sender: &mpsc::Sender<Event>) -> Result<(), &'static str> {
    let mut reader = NativeEvents::new(body);
    let mut index = 0;
    let mut active = false;
    loop {
        let e = tokio::select! {_=sender.closed()=>return Ok(()),e=reader.next()=>e?};
        match e["type"].as_str() {
            Some("response.created") => {
                send(
                    sender,
                    json!({"type":"message_start","message":message(&e["response"],true)?}),
                )
                .await?
            }
            Some("response.output_text.delta") => {
                if !active {
                    send(sender,json!({"type":"content_block_start","index":index,"content_block":{"type":"text","text":""}})).await?;
                    active = true;
                }
                send(sender,json!({"type":"content_block_delta","index":index,"delta":{"type":"text_delta","text":e["delta"]}})).await?;
            }
            Some("response.output_text.done") => {
                if !active && e["text"] == "" {
                    send(sender,json!({"type":"content_block_start","index":index,"content_block":{"type":"text","text":""}})).await?;
                    active = true;
                }
                close_text(sender, &mut active, &mut index).await?;
            }
            Some("response.output_item.done") if e["item"]["type"] == "function_call" => {
                close_text(sender, &mut active, &mut index).await?;
                let mut block = tool(&e["item"])?;
                block["input"] = json!({});
                send(
                    sender,
                    json!({"type":"content_block_start","index":index,"content_block":block}),
                )
                .await?;
                send(sender,json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":e["item"]["arguments"]}})).await?;
                send(sender, json!({"type":"content_block_stop","index":index})).await?;
                index += 1;
            }
            Some("response.completed" | "response.incomplete") => {
                close_text(sender, &mut active, &mut index).await?;
                send(sender,json!({"type":"message_delta","delta":{"stop_reason":stop(&e["response"]),"stop_sequence":null},"usage":usage(&e["response"])})).await?;
                send(sender, json!({"type":"message_stop"})).await?;
                return Ok(());
            }
            Some("response.failed") => {
                send(
                    sender,
                    error_value(
                        StatusCode::BAD_GATEWAY,
                        e["response"]["error"]["message"]
                            .as_str()
                            .unwrap_or("Generation failed"),
                    ),
                )
                .await?;
                return Ok(());
            }
            _ => {}
        }
    }
}
fn stream_response(mut body: Body) -> Response {
    let (sender, receiver) = mpsc::channel(8);
    tokio::spawn(async move {
        let result = adapt(&mut body, &sender).await;
        drop(body);
        if let Err(message) = result {
            let _ = send(&sender, error_value(StatusCode::BAD_GATEWAY, message)).await;
        }
    });
    Sse::new(Events(receiver))
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The arguments string of a replayed `tool_use` keeps the order the client wrote (the Original is Python: `json.loads`,
    /// then the template walks the dict in that order). It does not depend on a sort: `{"z":1,"a":2}` stays `z`, `a`.
    #[test]
    fn tool_use_arguments_keep_the_order_the_client_wrote() {
        let (native, _) = serde_json::from_value::<Request>(json!({"model":"fixture","max_tokens":8,"messages":[
            {"role":"user","content":"Do it"},
            {"role":"assistant","content":[{"type":"tool_use","id":"call","name":"work","input":{"z":1,"a":{"y":true,"b":[{"d":1,"c":2}]}}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"call","content":"ok"}]}
        ]})).unwrap().into_responses().unwrap();
        assert_eq!(
            native["input"][1]["arguments"],
            r#"{"z":1,"a":{"y":true,"b":[{"d":1,"c":2}]}}"#
        );
    }

    #[test]
    fn tool_results_preserve_errors_empty_content_and_success_bytes() {
        let text = "failure 🌍\n\"quote\" \\ path\u{0000}";
        let make = |result: Value| {
            serde_json::from_value::<Request>(json!({"model":"fixture","max_tokens":8,"messages":[
                {"role":"user","content":"Do it"},
                {"role":"assistant","content":[{"type":"tool_use","id":"call","name":"work","input":{}}]},
                {"role":"user","content":[result]}
            ]})).unwrap().into_responses()
        };
        for error in [None, Some(false), Some(true)] {
            for content in [
                None,
                Some(json!(text)),
                Some(json!([])),
                Some(json!([
                    {"type":"text","text":text}, {"type":"text","text":"last"}
                ])),
            ] {
                let normalized = match &content {
                    None => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(parts)) if parts.is_empty() => String::new(),
                    _ => format!("{text}\nlast"),
                };
                let mut result = json!({"type":"tool_result","tool_use_id":"call"});
                if let Some(content) = content {
                    result["content"] = content;
                }
                if let Some(error) = error {
                    result["is_error"] = json!(error);
                }
                let (native, _) = make(result).unwrap();
                let output = native["input"][2]["output"].as_str().unwrap();
                assert_eq!(native["input"][2]["call_id"], "call");
                assert_eq!(native["input"][2]["type"], "function_call_output");
                assert_eq!(native["input"].as_array().unwrap().len(), 3);
                if error == Some(true) {
                    // the exact bytes the model reads: sorted keys, compact, no ASCII escaping
                    // (`json.dumps(..., ensure_ascii=False, separators=(",", ":"), sort_keys=True)`)
                    assert_eq!(
                        output,
                        format!(
                            r#"{{"content":{},"is_error":true}}"#,
                            serde_json::to_string(&normalized).unwrap()
                        )
                    );
                    assert!(output.starts_with(r#"{"content":""#));
                } else {
                    assert_eq!(output, normalized);
                }
            }
        }
        for content in [
            Value::Null,
            json!(3),
            json!({}),
            json!([{"type":"image","source":{}}]),
        ] {
            assert!(make(json!({"type":"tool_result","tool_use_id":"call","content":content,"is_error":true})).is_err());
        }
        for flag in [json!("true"), json!(1), json!({})] {
            assert!(
                serde_json::from_value::<Block>(
                    json!({"type":"tool_result","tool_use_id":"call","is_error":flag})
                )
                .is_err()
            );
        }
    }
}
