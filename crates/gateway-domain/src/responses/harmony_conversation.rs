//! The Responses input as Harmony messages: the conversation, the replayed reasoning and tool calls, and the effort.

use crate::responses::request::CreateRequest;
use leleka_gateway_text::{prompt::Effort, response_tools::alias};
use leleka_harmony::{Message, Role, ToolCall};
use serde_json::Value;

/// The conversation of `request` (without the developer message) and any instruction messages found
/// in the input.
pub fn conversation(request: &CreateRequest) -> Result<(Vec<Message>, Vec<String>), String> {
    let mut messages = Vec::new();
    let mut instructions = Vec::new();
    if let Some(input) = request.input.as_str() {
        messages.push(Message::new(Role::User, input));
        return Ok((messages, instructions));
    }
    let items = request
        .input
        .as_array()
        .ok_or("input must be a string or array")?;
    let mut calls = Vec::<(String, ToolCall)>::new();
    let mut outputs = Vec::<(String, String)>::new();
    let mut reasoning = None::<String>;
    for item in items {
        let kind = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message");
        match kind {
            "reasoning" => {
                if reasoning.is_some() || !calls.is_empty() {
                    return Err("reasoning must precede its assistant message or tool calls".into());
                }
                reasoning = Some(reasoning_text(item)?);
            }
            "message" => {
                if !calls.is_empty() {
                    return Err(
                        "every replayed function call needs an output before the next message"
                            .into(),
                    );
                }
                let text = message_text(item)?;
                match item.get("role").and_then(Value::as_str) {
                    Some("system" | "developer") => instructions.push(text),
                    Some("user") => {
                        reasoning = None;
                        messages.push(Message::new(Role::User, text));
                    }
                    Some("assistant") => {
                        let mut message = Message::new(Role::Assistant, text);
                        message.thinking = reasoning.take();
                        messages.push(message);
                    }
                    _ => return Err("unsupported input message role".into()),
                }
            }
            "function_call" => {
                if !outputs.is_empty() {
                    return Err("new function calls cannot interrupt tool outputs".into());
                }
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or("function call needs call_id")?;
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("function call needs name")?;
                let namespace = match item.get("namespace") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(value)) => Some(value.as_str()),
                    _ => return Err("function namespace must be a string".into()),
                };
                let name = alias(name, namespace)?;
                if call_id.is_empty()
                    || name.is_empty()
                    || !name
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
                    || calls.iter().any(|(id, _)| id == call_id)
                {
                    return Err("function call has an invalid or duplicate identity".into());
                }
                if item.get("input").is_some() {
                    return Err("function call uses arguments, not input".into());
                }
                let arguments: Value = serde_json::from_str(
                    item["arguments"]
                        .as_str()
                        .ok_or("function call needs JSON arguments")?,
                )
                .map_err(|_| "function call arguments are not JSON")?;
                if !arguments.is_object() {
                    return Err("function call arguments must be an object".into());
                }
                calls.push((
                    call_id.to_owned(),
                    ToolCall {
                        name,
                        arguments,
                        content_type: None,
                    },
                ));
            }
            "custom_tool_call" | "custom_tool_call_output" => {
                return Err("custom tools are not supported by this model".into());
            }
            "function_call_output" => {
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or("tool output needs call_id")?;
                if !calls.iter().any(|(id, _)| id == call_id)
                    || outputs.iter().any(|(id, _)| id == call_id)
                {
                    return Err("tool output must match one preceding unresolved call_id".into());
                }
                outputs.push((call_id.to_owned(), output_text(item)?));
                if outputs.len() == calls.len() {
                    // the template renders one call per assistant message, each followed by its output
                    for (index, (call_id, call)) in calls.drain(..).enumerate() {
                        let assistant = Message {
                            role: Role::Assistant,
                            content: None,
                            thinking: if index == 0 { reasoning.take() } else { None },
                            tool_calls: vec![call],
                        };
                        messages.push(assistant);
                        let (_, value) = outputs
                            .iter()
                            .find(|(id, _)| *id == call_id)
                            .expect("every call has an output");
                        messages.push(Message::new(Role::Tool, value.clone()));
                    }
                    outputs.clear();
                }
            }
            _ => return Err("unsupported Responses input item".into()),
        }
    }
    if !calls.is_empty() {
        return Err("replayed function calls need all tool outputs".into());
    }
    if reasoning.is_some() {
        return Err(
            "reasoning replay needs a following assistant message, tool call, or user turn".into(),
        );
    }
    Ok((messages, instructions))
}

pub fn harmony_effort(effort: Effort) -> &'static str {
    match effort {
        Effort::None | Effort::Low => "low",
        Effort::Medium => "medium",
        Effort::High | Effort::XHigh => "high",
    }
}

pub fn message_text(item: &Value) -> Result<String, String> {
    match item.get("content") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if !matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("input_text" | "output_text")
                ) {
                    return Err("only text content parts are supported".into());
                }
                text.push_str(
                    part.get("text")
                        .and_then(Value::as_str)
                        .ok_or("text part needs text")?,
                );
            }
            Ok(text)
        }
        _ => Err("input message needs text content".into()),
    }
}

pub fn reasoning_text(item: &Value) -> Result<String, String> {
    if item.get("encrypted_content").is_some_and(|v| !v.is_null()) {
        return Err("encrypted reasoning replay is not supported".into());
    }
    let parts = item
        .get("content")
        .and_then(Value::as_array)
        .ok_or("reasoning replay requires raw reasoning_text content")?;
    let mut text = String::new();
    for part in parts {
        if part.get("type").and_then(Value::as_str) != Some("reasoning_text") {
            return Err("reasoning replay requires reasoning_text parts".into());
        }
        text.push_str(
            part.get("text")
                .and_then(Value::as_str)
                .ok_or("reasoning_text needs text")?,
        );
    }
    Ok(text)
}

pub fn output_text(item: &Value) -> Result<String, String> {
    match item.get("output") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => Ok(parts
            .iter()
            .map(|part| {
                if part["type"] != "input_text" {
                    return Err("tool output supports only input_text content parts");
                }
                part["text"].as_str().ok_or("tool output part needs text")
            })
            .collect::<Result<Vec<_>, _>>()?
            .join("\n")),
        _ => Err("tool output needs text or input_text parts".into()),
    }
}
