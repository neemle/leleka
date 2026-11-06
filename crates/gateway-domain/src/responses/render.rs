//! The Responses input as a prompt: instructions, replayed messages, tool calls and outputs, pictures and the
//! tool declarations, rendered through the model's chat template.

use crate::responses::effort::reasoning_effort;
use crate::responses::message::{Owned, mark_json};
use crate::responses::request::{CreateRequest, TextFormat};
use leleka_gateway_text::{
    prompt::{self, Message, Part, Role},
    response_tools::{self, Catalog},
};
use leleka_tokenizer::LiteralMarks;
use serde_json::{Value, json};
use std::collections::HashSet;

/// The rendered prompt and the sources of its pictures, in prompt order.
///
/// Control-token text inside a message is text: every string that comes from the client (instructions, message text, reasoning,
/// tool-call arguments, tool outputs, tool descriptions and schemas) goes through [`LiteralMarks::mark`] before the template
/// runs, and the tokenizer encodes the marks as ordinary text ([`Tokenizer::encode_marked`]). The markers this function and the
/// template write themselves (`<tool_call>`, `<tool_response>`, the template's turn and `<think>` markers) stay literal.
pub fn render_request_with<S>(
    request: &CreateRequest,
    marks: &LiteralMarks,
    template_span: impl FnOnce() -> S,
) -> Result<(String, Vec<String>), String> {
    let mark = |text: &str| marks.mark(text).into_owned();
    let mut owned = Vec::<Owned>::new();
    if let Some(instructions) = &request.instructions {
        owned.push(Owned::new(Role::System, mark(instructions), None));
    }
    if let Some(name) = request.forced_tool() {
        let kind = if request
            .tool_choice
            .as_ref()
            .is_some_and(|choice| choice["type"] == "custom")
        {
            "custom tool"
        } else {
            "function"
        };
        owned.push(Owned::new(
            Role::System,
            mark(&format!(
                "Call exactly one {kind} in this response: {name}. Do not call any other tool."
            )),
            None,
        ));
    } else if request.tools_required() {
        owned.push(Owned::new(
            Role::System,
            "Call at least one tool in this response.".to_owned(),
            None,
        ));
    }
    if let Some(allowed) = request.allowed_tools() {
        owned.push(Owned::new(Role::System, if allowed.is_empty() {
            "Do not call any tools in this response.".to_owned()
        } else {
            mark(&format!("Only these tools may be called in this response: {}. Do not call any other tool.", serde_json::to_string(allowed).expect("selector serialization")))
        }, None));
    }
    if request.parallel_tool_calls == Some(false)
        && !request.tools_disabled()
        && !request.tools.is_empty()
    {
        owned.push(Owned::new(
            Role::System,
            "Use at most one tool call in this response.".to_owned(),
            None,
        ));
    }
    if let Some(options) = &request.text {
        let instruction = match &options.format {
            TextFormat::Text => None,
            TextFormat::JsonObject => Some("Return exactly one JSON object as your final text response. Do not add Markdown fences or commentary.".to_owned()),
            TextFormat::JsonSchema { schema, .. } => Some(format!("Return exactly one JSON object matching this JSON Schema as your final text response. Do not add Markdown fences or commentary.\nJSON Schema: {schema}")),
        };
        if let Some(mut instruction) = instruction {
            if !request.tools_disabled() && !request.tools.is_empty() {
                instruction.push_str(" Function calls still use the tool-call format; this JSON requirement applies to your final text answer after any necessary tool results.");
            }
            owned.push(Owned::new(Role::System, mark(&instruction), None));
        }
    }
    if let Some(input) = request.input.as_str() {
        owned.push(Owned::new(Role::User, mark(input), None));
    } else {
        let items = request
            .input
            .as_array()
            .ok_or("input must be a string or array")?;
        let mut calls = Vec::<(String, String)>::new();
        let mut outputs = Vec::<(String, String)>::new();
        let mut custom_calls = HashSet::<String>::new();
        let mut reasoning = None::<String>;
        for item in items {
            let kind = item
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("message");
            match kind {
                "reasoning" => {
                    if reasoning.is_some() || !calls.is_empty() {
                        return Err(
                            "reasoning must precede its assistant message or tool calls".into()
                        );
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
                    reasoning = Some(mark(&text));
                }
                "message" => {
                    if !calls.is_empty() {
                        return Err(
                            "every replayed function call needs an output before the next message"
                                .into(),
                        );
                    }
                    let role = match item.get("role").and_then(Value::as_str) {
                        Some("system") => Role::System,
                        Some("developer") => Role::Developer,
                        Some("user") => Role::User,
                        Some("assistant") => Role::Assistant,
                        _ => return Err("unsupported input message role".into()),
                    };
                    let mut pictures: Option<Vec<Part>> = None;
                    let content = match item.get("content") {
                        Some(Value::String(text)) => mark(text),
                        Some(Value::Array(parts)) => {
                            let mut text = String::new();
                            let mut listed = Vec::new();
                            for part in parts {
                                match part.get("type").and_then(Value::as_str) {
                                    Some("input_text" | "output_text") => {
                                        let piece = mark(
                                            part.get("text")
                                                .and_then(Value::as_str)
                                                .ok_or("text part needs text")?,
                                        );
                                        text.push_str(&piece);
                                        listed.push(Part::Text(piece));
                                    }
                                    Some("input_image") => {
                                        listed.push(Part::Image(
                                            leleka_serving_policy::vision::image_source(part),
                                        ));
                                    }
                                    _ => {
                                        return Err(
                                            "only text and image content parts are supported"
                                                .into(),
                                        );
                                    }
                                }
                            }
                            if listed.iter().any(|part| matches!(part, Part::Image(_))) {
                                match role {
                                    Role::User => pictures = Some(listed),
                                    Role::System | Role::Developer => {
                                        return Err("System message cannot contain images.".into());
                                    }
                                    Role::Assistant => {
                                        return Err(
                                            "images are only supported in user messages".into()
                                        );
                                    }
                                }
                            }
                            text
                        }
                        _ => return Err("input message needs text content".into()),
                    };
                    if role != Role::Assistant
                        && let Some(thought) = reasoning.take()
                    {
                        owned.push(Owned::new(Role::Assistant, String::new(), Some(thought)));
                    }
                    if role == Role::Assistant
                        && let Some(Owned {
                            role: Role::Assistant,
                            content: previous,
                            reasoning: thought,
                            parts: None,
                        }) = owned.last_mut()
                    {
                        if !previous.is_empty() && !content.is_empty() {
                            previous.push('\n');
                        }
                        previous.push_str(&content);
                        if let Some(next) = reasoning.take() {
                            let current = thought.get_or_insert_with(String::new);
                            current.push_str(&next);
                        }
                    } else {
                        let mut message = Owned::new(role, content, reasoning.take());
                        message.parts = pictures;
                        owned.push(message);
                    }
                }
                "function_call" | "custom_tool_call" => {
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
                    let name = response_tools::alias(name, namespace)?;
                    if call_id.is_empty()
                        || name.is_empty()
                        || !name.bytes().all(|byte| {
                            byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
                        })
                        || calls.iter().any(|(id, _)| id == call_id)
                    {
                        return Err("function call has an invalid or duplicate identity".into());
                    }
                    let custom = kind == "custom_tool_call";
                    let arguments: Value = if custom {
                        if item.get("arguments").is_some() {
                            return Err("custom tool call uses input, not arguments".into());
                        }
                        custom_calls.insert(call_id.to_owned());
                        json!({"input":item["input"].as_str().ok_or("custom tool call needs text input")?})
                    } else {
                        if item.get("input").is_some() {
                            return Err("function call uses arguments, not input".into());
                        }
                        let arguments = item["arguments"]
                            .as_str()
                            .ok_or("function call needs JSON arguments")?;
                        serde_json::from_str(arguments)
                            .map_err(|_| "function call arguments are not JSON")?
                    };
                    let properties = arguments
                        .as_object()
                        .ok_or("function call arguments must be an object")?;
                    let mut markup = format!("<tool_call>\n<function={name}>\n");
                    for (parameter, value) in properties {
                        if parameter.is_empty()
                            || !parameter.bytes().all(|byte| {
                                byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
                            })
                        {
                            return Err("function argument name cannot be rendered safely".into());
                        }
                        markup.push_str("<parameter=");
                        markup.push_str(parameter);
                        markup.push_str(">\n");
                        if let Some(text) = value.as_str() {
                            markup.push_str(&mark(text));
                        } else {
                            markup.push_str(&mark(&value.to_string()));
                        }
                        markup.push_str("\n</parameter>\n");
                    }
                    markup.push_str("</function>\n</tool_call>");
                    calls.push((call_id.to_owned(), markup));
                }
                "function_call_output" | "custom_tool_call_output" => {
                    let call_id = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .ok_or("tool output needs call_id")?;
                    if custom_calls.contains(call_id) != (kind == "custom_tool_call_output") {
                        return Err("tool output kind must match its preceding call".into());
                    }
                    let output = match item.get("output") {
                        Some(Value::String(text)) => mark(text),
                        Some(Value::Array(parts)) => parts
                            .iter()
                            .map(|part| {
                                if part["type"] != "input_text" {
                                    return Err(
                                        "tool output supports only input_text content parts",
                                    );
                                }
                                part["text"].as_str().ok_or("tool output part needs text")
                            })
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .map(mark)
                            .collect::<Vec<_>>()
                            .join("\n"),
                        _ => return Err("tool output needs text or input_text parts".into()),
                    };
                    if !calls.iter().any(|(id, _)| id == call_id)
                        || outputs.iter().any(|(id, _)| id == call_id)
                    {
                        return Err(
                            "tool output must match one preceding unresolved call_id".into()
                        );
                    }
                    outputs.push((call_id.to_owned(), output.to_owned()));
                    if outputs.len() == calls.len() {
                        let call_text = calls
                            .iter()
                            .map(|(_, markup)| markup.as_str())
                            .collect::<Vec<_>>()
                            .join("\n");
                        // Qwen's tool_response blocks carry no call_id. Restore
                        // call order so parallel results cannot change identity.
                        let output_text = calls
                            .iter()
                            .map(|(call_id, _)| {
                                let (_, value) = outputs
                                    .iter()
                                    .find(|(id, _)| id == call_id)
                                    .expect("all distinct call IDs have an output");
                                format!("<tool_response>\n{value}\n</tool_response>")
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        if let Some(Owned {
                            role: Role::Assistant,
                            content,
                            reasoning: thought,
                            parts: None,
                        }) = owned.last_mut()
                        {
                            content.truncate(content.trim_end().len());
                            if !content.is_empty() {
                                content.push_str("\n\n");
                            }
                            content.push_str(&call_text);
                            if let Some(next) = reasoning.take() {
                                thought.get_or_insert_with(String::new).push_str(&next);
                            }
                        } else {
                            owned.push(Owned::new(Role::Assistant, call_text, reasoning.take()));
                        }
                        owned.push(Owned::new(Role::User, output_text, None));
                        calls.clear();
                        outputs.clear();
                        custom_calls.clear();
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
                "reasoning replay needs a following assistant message, tool call, or user turn"
                    .into(),
            );
        }
    }
    // The pinned Qwen template only accepts leading instruction messages.
    // Keep all instruction text and its order/authority; never demote a late
    // developer instruction (including approval criteria) into user content.
    owned.sort_by_key(|o| !matches!(o.role, Role::System | Role::Developer));
    let messages = owned
        .iter()
        .map(|o| Message {
            role: o.role,
            content: &o.content,
            reasoning: o.reasoning.as_deref(),
            parts: o.parts.as_deref(),
        })
        .collect::<Vec<_>>();
    let catalog = Catalog::new(&request.tools)?;
    let flat: Vec<Value> = if request.tools_disabled() {
        Vec::new()
    } else {
        catalog
            .flat
            .iter()
            .map(|tool| mark_json(marks, tool))
            .collect()
    };
    let _template = template_span();
    prompt::render_with_images(
        &messages,
        reasoning_effort(request).map_err(|(_, message)| message.to_owned())?,
        &flat,
    )
}
