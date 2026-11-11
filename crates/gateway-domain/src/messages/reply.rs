//! The Anthropic Messages reply as the native Responses object says it: message, content blocks, stop reason,
//! usage, and the error envelope.

use serde_json::{Value, json};

pub fn error_type(status: u16) -> &'static str {
    match status {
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
pub fn error_value(status: u16, message: &str) -> Value {
    json!({"type":"error","error":{"type":error_type(status),"message":message}})
}
pub fn usage(r: &Value) -> Value {
    let u = &r["usage"];
    let cached = u["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    json!({
        "input_tokens": u["input_tokens"].as_u64().unwrap_or(0).saturating_sub(cached),
        "output_tokens": u["output_tokens"].as_u64().unwrap_or(0),
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": 0
    })
}
pub fn stop(r: &Value) -> &'static str {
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
pub fn tool(item: &Value) -> Result<Value, &'static str> {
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
pub fn message(r: &Value, initial: bool) -> Result<Value, &'static str> {
    let mut content = Vec::new();
    if !initial && let Some(items) = r["output"].as_array() {
        for item in items {
            push_item_blocks(&mut content, item)?;
        }
    }
    let stop_reason = if initial { Value::Null } else { json!(stop(r)) };
    Ok(json!({
        "id": format!("msg_{}", r["id"].as_str().unwrap_or("unknown")),
        "type": "message",
        "role": "assistant",
        "model": r["model"],
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": usage(r),
    }))
}

/// The content blocks one output item adds: a tool use, or the text parts of a message.
fn push_item_blocks(content: &mut Vec<Value>, item: &Value) -> Result<(), &'static str> {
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
    Ok(())
}
