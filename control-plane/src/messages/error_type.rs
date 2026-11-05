//! Moved out of the parent module by STRA-338: fn error_type, fn error_value, fn error, fn protocol, fn usage, fn stop ....

#[allow(unused_imports)]
use super::*;

pub(super) fn error_type(status: StatusCode) -> &'static str {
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
pub(super) fn error(status: StatusCode, message: &str) -> Response {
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
pub(super) fn usage(r: &Value) -> Value {
    let u = &r["usage"];
    let cached = u["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    json!({"input_tokens":u["input_tokens"].as_u64().unwrap_or(0).saturating_sub(cached),"output_tokens":u["output_tokens"].as_u64().unwrap_or(0),"cache_read_input_tokens":cached,"cache_creation_input_tokens":0})
}
pub(super) fn stop(r: &Value) -> &'static str {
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
pub(super) fn tool(item: &Value) -> Result<Value, &'static str> {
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
pub(super) fn message(r: &Value, initial: bool) -> Result<Value, &'static str> {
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
