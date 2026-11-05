//! Moved out of the parent module by STRA-338: fn completion, fn error, fn create, impl Stream_for_Events, fn send, fn chunk ....

#[allow(unused_imports)]
use super::*;

pub(super) fn completion(response: &Value) -> Value {
    let mut text = String::new();
    let mut calls = Vec::new();
    if let Some(items) = response["output"].as_array() {
        for item in items {
            if item["type"] == "function_call" {
                calls.push(call(item));
            }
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
    }
    let mut message = json!({"role":"assistant","content":if text.is_empty() && !calls.is_empty() {Value::Null} else {json!(text)},"refusal":null});
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    let mut value = identity(response, "chat.completion");
    value["choices"] =
        json!([{"index":0,"message":message,"finish_reason":finish(response),"logprobs":null}]);
    value["usage"] = usage(response);
    value
}
pub(super) fn error(
    status: StatusCode,
    code: &str,
    param: Option<&str>,
    message: &str,
) -> Response {
    (status,Json(json!({"error":{"type":if status.is_server_error(){"server_error"}else{"invalid_request_error"},"code":code,"param":param,"message":message}}))).into_response()
}

pub async fn create(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(body) = match body {
        Ok(body) => body,
        Err(e) => return error(e.status(), "invalid_json", None, &e.to_string()),
    };
    // Sampling extensions (top_k, min_p, penalties, seed, ...) are validated once, by the native request.
    let (body, extensions) = crate::sampling::split_extensions(body);
    let request: Request = match serde_json::from_value(body) {
        Ok(r) => r,
        Err(e) => {
            return error(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                None,
                &e.to_string(),
            );
        }
    };
    let (mut request, stream, include_usage) = match request.into_responses() {
        Ok(r) => r,
        Err((p, m)) => {
            return error(
                StatusCode::BAD_REQUEST,
                "unsupported_chat_feature",
                Some(p),
                m,
            );
        }
    };
    for (key, value) in extensions {
        request[key] = value;
    }
    let response = responses::create(State(state), Ok(Json(request))).await;
    if stream && response.status().is_success() {
        return stream_response(response.into_body(), include_usage);
    }
    let status = response.status();
    // a refusal that tells the client when to come back (503 memory_pressure) keeps its Retry-After through the re-wrapping below
    let retry_after = response
        .headers()
        .get(axum::http::header::RETRY_AFTER)
        .cloned();
    let bytes = match to_bytes(response.into_body(), MAX_EVENT).await {
        Ok(b) => b,
        Err(_) => {
            return error(
                StatusCode::BAD_GATEWAY,
                "response_too_large",
                None,
                "native response could not be read within the adapter limit",
            );
        }
    };
    let mut value: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => {
            return error(
                StatusCode::BAD_GATEWAY,
                "invalid_native_response",
                None,
                "native response was not JSON",
            );
        }
    };
    if !status.is_success() {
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
            refusal
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, retry_after);
        }
        return refusal;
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
    sender
        .send(Event::default().data(value.to_string()))
        .await
        .map_err(|_| "client disconnected")
}
pub(super) fn chunk(base: &Value, delta: Value, reason: Value, include_usage: bool) -> Value {
    let mut v = base.clone();
    v["choices"] = json!([{"index":0,"delta":delta,"finish_reason":reason,"logprobs":null}]);
    if include_usage {
        v["usage"] = Value::Null;
    }
    v
}
pub(super) async fn adapt(
    body: &mut Body,
    sender: &mpsc::Sender<Event>,
    include_usage: bool,
) -> Result<(), &'static str> {
    let mut reader = NativeEvents::new(body);
    let mut base = None;
    let mut calls = 0;
    loop {
        let event =
            tokio::select! { _=sender.closed()=>return Ok(()), event=reader.next()=>event? };
        match event["type"].as_str() {
            Some("response.created") => {
                let value = identity(&event["response"], "chat.completion.chunk");
                send(
                    sender,
                    chunk(
                        &value,
                        json!({"role":"assistant","content":""}),
                        Value::Null,
                        include_usage,
                    ),
                )
                .await?;
                base = Some(value);
            }
            Some("response.output_text.delta") => {
                send(
                    sender,
                    chunk(
                        base.as_ref().ok_or("missing stream identity")?,
                        json!({"content":event["delta"]}),
                        Value::Null,
                        include_usage,
                    ),
                )
                .await?;
            }
            Some("response.output_item.done") if event["item"]["type"] == "function_call" => {
                let mut item = call(&event["item"]);
                item["index"] = json!(calls);
                calls += 1;
                send(
                    sender,
                    chunk(
                        base.as_ref().ok_or("missing stream identity")?,
                        json!({"tool_calls":[item]}),
                        Value::Null,
                        include_usage,
                    ),
                )
                .await?;
            }
            Some("response.completed" | "response.incomplete") => {
                let base = base.as_ref().ok_or("missing stream identity")?;
                send(
                    sender,
                    chunk(
                        base,
                        json!({}),
                        json!(finish(&event["response"])),
                        include_usage,
                    ),
                )
                .await?;
                if include_usage {
                    let mut v = base.clone();
                    v["choices"] = json!([]);
                    v["usage"] = usage(&event["response"]);
                    send(sender, v).await?;
                }
                sender
                    .send(Event::default().data("[DONE]"))
                    .await
                    .map_err(|_| "client disconnected")?;
                return Ok(());
            }
            Some("response.failed") => {
                send(sender, json!({"error":event["response"]["error"]})).await?;
                sender
                    .send(Event::default().data("[DONE]"))
                    .await
                    .map_err(|_| "client disconnected")?;
                return Ok(());
            }
            _ => {}
        }
    }
}
