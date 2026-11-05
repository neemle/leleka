//! Moved out of the parent module by STRA-338: fn conversation, fn harmony_effort, fn render_at, fn render_dated, fn render.

#[allow(unused_imports)]
use super::*;

/// The conversation of `request` (without the developer message) and any instruction messages found
/// in the input.
pub(super) fn conversation(request: &CreateRequest) -> Result<(Vec<Message>, Vec<String>), String> {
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

pub(super) fn harmony_effort(effort: Effort) -> &'static str {
    match effort {
        Effort::None | Effort::Low => "low",
        Effort::Medium => "medium",
        Effort::High | Effort::XHigh => "high",
    }
}

/// Render the Harmony prompt for `request` as of `date` (`YYYY-MM-DD`).
#[cfg(test)]
pub(in super::super) fn render_at(
    request: &CreateRequest,
    date: &str,
    sentinel_markers: bool,
) -> Result<String, String> {
    render_dated(request, Some(date), sentinel_markers)
}

/// As [`render_at`]; without a date the system message has no `Current date:` line.
pub(super) fn render_dated(
    request: &CreateRequest,
    date: Option<&str>,
    sentinel_markers: bool,
) -> Result<String, String> {
    let (mut messages, input_instructions) = conversation(request)?;
    if !matches!(
        messages.last().map(|m| m.role),
        Some(Role::User | Role::Tool)
    ) {
        return Err("generation needs a final user message or tool output".into());
    }
    let mut developer = instruction_texts(request);
    developer.extend(input_instructions);
    developer.retain(|text| !text.trim().is_empty());
    if !developer.is_empty() {
        messages.insert(0, Message::new(Role::Developer, developer.join("\n\n")));
    }
    let tools: Vec<Tool> = if request.tools_disabled() {
        Vec::new()
    } else {
        Catalog::new(&request.tools)?
            .flat
            .iter()
            .map(|tool| {
                Ok(Tool {
                    name: tool
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or("tool needs a name")?
                        .to_owned(),
                    description: tool
                        .get("description")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    parameters: tool
                        .get("parameters")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({})),
                })
            })
            .collect::<Result<_, &'static str>>()?
    };
    let mut options = RenderOptions::new(date.unwrap_or_default());
    options.omit_date = date.is_none();
    options.sentinel_markers = sentinel_markers;
    options.reasoning_effort =
        harmony_effort(reasoning_effort(request).map_err(|(_, message)| message.to_owned())?)
            .to_owned();
    leleka_harmony::render(&messages, &tools, &options).map_err(|e| e.to_string())
}

/// Render the Harmony prompt for `request` with today's date. The special markers are written as
/// sentinel characters, which the gpt-oss codec turns into the special tokens: text from the client can
/// never forge a marker.
pub(in super::super) fn render(request: &CreateRequest) -> Result<String, String> {
    match PROMPT_DATE.get().unwrap_or(&PromptDate::Utc) {
        PromptDate::Utc => render_dated(request, Some(&today()), true),
        PromptDate::Fixed(date) => render_dated(request, Some(date), true),
        PromptDate::None => render_dated(request, None, true),
    }
}
