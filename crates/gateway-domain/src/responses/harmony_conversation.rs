//! The Responses input as Harmony messages: the conversation, the replayed reasoning and tool calls, and the effort.

use crate::responses::request::CreateRequest;
use leleka_gateway_text::{prompt::Effort, response_tools::alias};
use leleka_harmony::{Message, Role, ToolCall};
use serde_json::Value;

/// The conversation of `request` (without the developer message) and any instruction messages found
/// in the input.
pub fn conversation(request: &CreateRequest) -> Result<(Vec<Message>, Vec<String>), String> {
    let mut replay = Replay::default();
    if let Some(input) = request.input.as_str() {
        replay.messages.push(Message::new(Role::User, input));
        return Ok((replay.messages, replay.instructions));
    }
    let items = request
        .input
        .as_array()
        .ok_or("input must be a string or array")?;
    for item in items {
        replay.item(item)?;
    }
    replay.finish()
}

/// What the input items accumulate: the messages so far and the calls, outputs and reasoning not yet placed.
#[derive(Default)]
struct Replay {
    messages: Vec<Message>,
    instructions: Vec<String>,
    calls: Vec<(String, ToolCall)>,
    outputs: Vec<(String, String)>,
    reasoning: Option<String>,
}

impl Replay {
    fn item(&mut self, item: &Value) -> Result<(), String> {
        let kind = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message");
        match kind {
            "reasoning" => self.reasoning_item(item),
            "message" => self.message_item(item),
            "function_call" => self.function_call_item(item),
            "custom_tool_call" | "custom_tool_call_output" => {
                Err("custom tools are not supported by this model".into())
            }
            "function_call_output" => self.function_output_item(item),
            _ => Err("unsupported Responses input item".into()),
        }
    }

    fn reasoning_item(&mut self, item: &Value) -> Result<(), String> {
        if self.reasoning.is_some() || !self.calls.is_empty() {
            return Err("reasoning must precede its assistant message or tool calls".into());
        }
        self.reasoning = Some(reasoning_text(item)?);
        Ok(())
    }

    fn message_item(&mut self, item: &Value) -> Result<(), String> {
        if !self.calls.is_empty() {
            return Err(
                "every replayed function call needs an output before the next message".into(),
            );
        }
        let text = message_text(item)?;
        match item.get("role").and_then(Value::as_str) {
            Some("system" | "developer") => self.instructions.push(text),
            Some("user") => {
                self.reasoning = None;
                self.messages.push(Message::new(Role::User, text));
            }
            Some("assistant") => {
                let mut message = Message::new(Role::Assistant, text);
                message.thinking = self.reasoning.take();
                self.messages.push(message);
            }
            _ => return Err("unsupported input message role".into()),
        }
        Ok(())
    }

    fn function_call_item(&mut self, item: &Value) -> Result<(), String> {
        if !self.outputs.is_empty() {
            return Err("new function calls cannot interrupt tool outputs".into());
        }
        let (call_id, name) = self.call_identity(item)?;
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
        let call = ToolCall {
            name,
            arguments,
            content_type: None,
        };
        self.calls.push((call_id.to_owned(), call));
        Ok(())
    }

    /// The `call_id` and the aliased name of a function call item; the identity must be valid and new.
    fn call_identity<'a>(&self, item: &'a Value) -> Result<(&'a str, String), String> {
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
            || !is_tool_name(&name)
            || self.calls.iter().any(|(id, _)| id == call_id)
        {
            return Err("function call has an invalid or duplicate identity".into());
        }
        Ok((call_id, name))
    }

    fn function_output_item(&mut self, item: &Value) -> Result<(), String> {
        let call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .ok_or("tool output needs call_id")?;
        if !self.calls.iter().any(|(id, _)| id == call_id)
            || self.outputs.iter().any(|(id, _)| id == call_id)
        {
            return Err("tool output must match one preceding unresolved call_id".into());
        }
        self.outputs.push((call_id.to_owned(), output_text(item)?));
        if self.outputs.len() == self.calls.len() {
            self.place_calls_with_outputs();
        }
        Ok(())
    }

    /// The template renders one call per assistant message, each followed by its output.
    fn place_calls_with_outputs(&mut self) {
        for (index, (call_id, call)) in self.calls.drain(..).enumerate() {
            let assistant = Message {
                role: Role::Assistant,
                content: None,
                thinking: if index == 0 {
                    self.reasoning.take()
                } else {
                    None
                },
                tool_calls: vec![call],
            };
            self.messages.push(assistant);
            let (_, value) = self
                .outputs
                .iter()
                .find(|(id, _)| *id == call_id)
                .expect("every call has an output");
            self.messages.push(Message::new(Role::Tool, value.clone()));
        }
        self.outputs.clear();
    }

    fn finish(self) -> Result<(Vec<Message>, Vec<String>), String> {
        if !self.calls.is_empty() {
            return Err("replayed function calls need all tool outputs".into());
        }
        if self.reasoning.is_some() {
            return Err(
                "reasoning replay needs a following assistant message, tool call, or user turn"
                    .into(),
            );
        }
        Ok((self.messages, self.instructions))
    }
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

/// A function name the template can render: ASCII letters, digits, `_` and `-`.
fn is_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}
