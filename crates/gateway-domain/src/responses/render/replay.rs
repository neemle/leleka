//! The replayed input items (reasoning, messages, tool calls and their outputs) as chat messages.

use crate::responses::message::Owned;
use leleka_gateway_text::{
    prompt::{Part, Role},
    response_tools,
};
use leleka_tokenizer::LiteralMarks;
use serde_json::{Value, json};
use std::collections::HashSet;

/// The state of one replay: the calls waiting for their outputs, the outputs seen so far and a reasoning item
/// waiting for the message or call it belongs to.
struct Replay<'a> {
    marks: &'a LiteralMarks,
    owned: &'a mut Vec<Owned>,
    calls: Vec<(String, String)>,
    outputs: Vec<(String, String)>,
    custom_calls: HashSet<String>,
    reasoning: Option<String>,
}

/// Appends the messages the items stand for to `owned`; an item that cannot be replayed is an error.
pub(super) fn replay_items(owned: &mut Vec<Owned>, items: &[Value], marks: &LiteralMarks) -> Result<(), String> {
    let mut replay = Replay {
        marks,
        owned,
        calls: Vec::new(),
        outputs: Vec::new(),
        custom_calls: HashSet::new(),
        reasoning: None,
    };
    for item in items {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("message");
        match kind {
            "reasoning" => replay.reasoning_item(item)?,
            "message" => replay.message_item(item)?,
            "function_call" | "custom_tool_call" => replay.call_item(item, kind)?,
            "function_call_output" | "custom_tool_call_output" => replay.output_item(item, kind)?,
            _ => return Err("unsupported Responses input item".into()),
        }
    }
    replay.finish()
}

impl Replay<'_> {
    fn mark(&self, text: &str) -> String {
        self.marks.mark(text).into_owned()
    }

    fn finish(&self) -> Result<(), String> {
        if !self.calls.is_empty() {
            return Err("replayed function calls need all tool outputs".into());
        }
        if self.reasoning.is_some() {
            return Err("reasoning replay needs a following assistant message, tool call, or user turn".into());
        }
        Ok(())
    }

    fn reasoning_item(&mut self, item: &Value) -> Result<(), String> {
        if self.reasoning.is_some() || !self.calls.is_empty() {
            return Err("reasoning must precede its assistant message or tool calls".into());
        }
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
        self.reasoning = Some(self.mark(&text));
        Ok(())
    }

    fn message_item(&mut self, item: &Value) -> Result<(), String> {
        if !self.calls.is_empty() {
            return Err("every replayed function call needs an output before the next message".into());
        }
        let role = message_role(item)?;
        let (content, pictures) = self.message_content(item, role)?;
        if role != Role::Assistant
            && let Some(thought) = self.reasoning.take()
        {
            self.owned
                .push(Owned::new(Role::Assistant, String::new(), Some(thought)));
        }
        self.append_message(role, content, pictures);
        Ok(())
    }

    /// An assistant message continues a directly preceding plain assistant message; any other message is new.
    fn append_message(&mut self, role: Role, content: String, pictures: Option<Vec<Part>>) {
        if role == Role::Assistant
            && let Some(Owned {
                role: Role::Assistant,
                content: previous,
                reasoning: thought,
                parts: None,
            }) = self.owned.last_mut()
        {
            if !previous.is_empty() && !content.is_empty() {
                previous.push('\n');
            }
            previous.push_str(&content);
            if let Some(next) = self.reasoning.take() {
                let current = thought.get_or_insert_with(String::new);
                current.push_str(&next);
            }
        } else {
            let mut message = Owned::new(role, content, self.reasoning.take());
            message.parts = pictures;
            self.owned.push(message);
        }
    }

    /// The marked text of a message and, for a user message with pictures, its parts in order.
    fn message_content(&self, item: &Value, role: Role) -> Result<(String, Option<Vec<Part>>), String> {
        match item.get("content") {
            Some(Value::String(text)) => Ok((self.mark(text), None)),
            Some(Value::Array(parts)) => {
                let mut text = String::new();
                let mut listed = Vec::new();
                for part in parts {
                    self.content_part(part, &mut text, &mut listed)?;
                }
                let mut pictures = None;
                if listed.iter().any(|part| matches!(part, Part::Image(_))) {
                    match role {
                        Role::User => pictures = Some(listed),
                        Role::System | Role::Developer => {
                            return Err("System message cannot contain images.".into());
                        }
                        Role::Assistant => {
                            return Err("images are only supported in user messages".into());
                        }
                    }
                }
                Ok((text, pictures))
            }
            _ => Err("input message needs text content".into()),
        }
    }

    fn content_part(&self, part: &Value, text: &mut String, listed: &mut Vec<Part>) -> Result<(), String> {
        match part.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text") => {
                let piece = self.mark(part.get("text").and_then(Value::as_str).ok_or("text part needs text")?);
                text.push_str(&piece);
                listed.push(Part::Text(piece));
            }
            Some("input_image") => {
                listed.push(Part::Image(leleka_serving_policy::vision::image_source(part)));
            }
            _ => {
                return Err("only text and image content parts are supported".into());
            }
        }
        Ok(())
    }

    fn call_item(&mut self, item: &Value, kind: &str) -> Result<(), String> {
        if !self.outputs.is_empty() {
            return Err("new function calls cannot interrupt tool outputs".into());
        }
        let (call_id, name) = self.call_identity(item)?;
        let arguments = self.call_arguments(item, call_id, kind == "custom_tool_call")?;
        let properties = arguments
            .as_object()
            .ok_or("function call arguments must be an object")?;
        let markup = self.call_markup(&name, properties)?;
        self.calls.push((call_id.to_owned(), markup));
        Ok(())
    }

    /// The JSON arguments of a call item: the `arguments` string of a function call, or the `input` of a custom call
    /// (which also records the call id as custom).
    fn call_arguments(&mut self, item: &Value, call_id: &str, custom: bool) -> Result<Value, String> {
        if custom {
            if item.get("arguments").is_some() {
                return Err("custom tool call uses input, not arguments".into());
            }
            self.custom_calls.insert(call_id.to_owned());
            Ok(json!({"input":item["input"].as_str().ok_or("custom tool call needs text input")?}))
        } else {
            if item.get("input").is_some() {
                return Err("function call uses arguments, not input".into());
            }
            let arguments = item["arguments"].as_str().ok_or("function call needs JSON arguments")?;
            Ok(serde_json::from_str(arguments).map_err(|_| "function call arguments are not JSON")?)
        }
    }

    /// The call id and the aliased tool name of a call item; both are validated and the id must be new.
    fn call_identity<'v>(&self, item: &'v Value) -> Result<(&'v str, String), String> {
        let call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .ok_or("function call needs call_id")?;
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .ok_or("function call needs name")?;
        let name = response_tools::alias(name, namespace_of(item)?)?;
        if call_id.is_empty()
            || name.is_empty()
            || !is_safe_identifier(&name)
            || self.calls.iter().any(|(id, _)| id == call_id)
        {
            return Err("function call has an invalid or duplicate identity".into());
        }
        Ok((call_id, name))
    }

    /// The `<tool_call>` block of one call.
    fn call_markup(&self, name: &str, properties: &serde_json::Map<String, Value>) -> Result<String, String> {
        let mut markup = format!("<tool_call>\n<function={name}>\n");
        for (parameter, value) in properties {
            if parameter.is_empty() || !is_safe_identifier(parameter) {
                return Err("function argument name cannot be rendered safely".into());
            }
            markup.push_str("<parameter=");
            markup.push_str(parameter);
            markup.push_str(">\n");
            if let Some(text) = value.as_str() {
                markup.push_str(&self.mark(text));
            } else {
                markup.push_str(&self.mark(&value.to_string()));
            }
            markup.push_str("\n</parameter>\n");
        }
        markup.push_str("</function>\n</tool_call>");
        Ok(markup)
    }

    fn output_item(&mut self, item: &Value, kind: &str) -> Result<(), String> {
        let call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .ok_or("tool output needs call_id")?;
        if self.custom_calls.contains(call_id) != (kind == "custom_tool_call_output") {
            return Err("tool output kind must match its preceding call".into());
        }
        let output = self.output_text(item)?;
        if !self.calls.iter().any(|(id, _)| id == call_id) || self.outputs.iter().any(|(id, _)| id == call_id) {
            return Err("tool output must match one preceding unresolved call_id".into());
        }
        self.outputs.push((call_id.to_owned(), output));
        if self.outputs.len() == self.calls.len() {
            self.flush_exchange();
        }
        Ok(())
    }

    /// The marked text of a tool output: a string, or the `input_text` parts joined by newlines.
    fn output_text(&self, item: &Value) -> Result<String, String> {
        Ok(match item.get("output") {
            Some(Value::String(text)) => self.mark(text),
            Some(Value::Array(parts)) => parts
                .iter()
                .map(|part| {
                    if part["type"] != "input_text" {
                        return Err("tool output supports only input_text content parts");
                    }
                    part["text"].as_str().ok_or("tool output part needs text")
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .map(|text| self.mark(text))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => return Err("tool output needs text or input_text parts".into()),
        })
    }

    /// Every call has its output: the calls close the assistant turn and the outputs open a user turn.
    fn flush_exchange(&mut self) {
        let call_text = self.call_text();
        let output_text = self.output_text_in_call_order();
        if let Some(Owned {
            role: Role::Assistant,
            content,
            reasoning: thought,
            parts: None,
        }) = self.owned.last_mut()
        {
            content.truncate(content.trim_end().len());
            if !content.is_empty() {
                content.push_str("\n\n");
            }
            content.push_str(&call_text);
            if let Some(next) = self.reasoning.take() {
                thought.get_or_insert_with(String::new).push_str(&next);
            }
        } else {
            self.owned
                .push(Owned::new(Role::Assistant, call_text, self.reasoning.take()));
        }
        self.owned.push(Owned::new(Role::User, output_text, None));
        self.calls.clear();
        self.outputs.clear();
        self.custom_calls.clear();
    }

    /// The `<tool_call>` blocks of the pending calls, one per line.
    fn call_text(&self) -> String {
        self.calls
            .iter()
            .map(|(_, markup)| markup.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The `<tool_response>` blocks, one per call, in the order of the calls.
    fn output_text_in_call_order(&self) -> String {
        // Qwen's tool_response blocks carry no call_id. Restore
        // call order so parallel results cannot change identity.
        self.calls
            .iter()
            .map(|(call_id, _)| {
                let (_, value) = self
                    .outputs
                    .iter()
                    .find(|(id, _)| id == call_id)
                    .expect("all distinct call IDs have an output");
                format!("<tool_response>\n{value}\n</tool_response>")
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn message_role(item: &Value) -> Result<Role, String> {
    match item.get("role").and_then(Value::as_str) {
        Some("system") => Ok(Role::System),
        Some("developer") => Ok(Role::Developer),
        Some("user") => Ok(Role::User),
        Some("assistant") => Ok(Role::Assistant),
        _ => Err("unsupported input message role".into()),
    }
}

fn namespace_of(item: &Value) -> Result<Option<&str>, String> {
    match item.get("namespace") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.as_str())),
        _ => Err("function namespace must be a string".into()),
    }
}

/// ASCII letters, digits, `_` and `-` only: a name that is safe to write into the tool-call markup.
fn is_safe_identifier(name: &str) -> bool {
    name.bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}
