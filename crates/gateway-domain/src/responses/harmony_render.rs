//! The Harmony prompt of a gpt-oss request: the developer message from the request's constraints, the tools, and the
//! rendering through `leleka-harmony`. The date comes from the caller.

use crate::responses::effort::reasoning_effort;
use crate::responses::harmony_conversation::{conversation, harmony_effort};
use crate::responses::request::{CreateRequest, TextFormat};
use leleka_gateway_text::response_tools::Catalog;
use leleka_harmony::{Message, RenderOptions, Role, Tool};
use serde_json::Value;

/// Instruction texts for the developer message: the request's instructions, then the constraints that
/// `tool_choice`, `parallel_tool_calls` and `text.format` put on this response.
pub fn instruction_texts(request: &CreateRequest) -> Vec<String> {
    let mut texts = Vec::new();
    if let Some(instructions) = &request.instructions {
        texts.push(instructions.clone());
    }
    if let Some(name) = request.forced_tool() {
        texts.push(format!(
            "Call exactly one function in this response: {name}. Do not call any other tool."
        ));
    } else if request.tools_required() {
        texts.push("Call at least one tool in this response.".to_owned());
    }
    if let Some(allowed) = request.allowed_tools() {
        texts.push(if allowed.is_empty() {
            "Do not call any tools in this response.".to_owned()
        } else {
            format!(
                "Only these tools may be called in this response: {}. Do not call any other tool.",
                serde_json::to_string(allowed).expect("selector serialization")
            )
        });
    }
    if request.parallel_tool_calls == Some(false)
        && !request.tools_disabled()
        && !request.tools.is_empty()
    {
        texts.push("Use at most one tool call in this response.".to_owned());
    }
    if let Some(options) = &request.text {
        let instruction = match &options.format {
            TextFormat::Text => None,
            TextFormat::JsonObject => Some("Return exactly one JSON object as your final text response. Do not add Markdown fences or commentary.".to_owned()),
            TextFormat::JsonSchema { schema, .. } => Some(format!("Return exactly one JSON object matching this JSON Schema as your final text response. Do not add Markdown fences or commentary.\nJSON Schema: {schema}")),
        };
        if let Some(mut instruction) = instruction {
            if !request.tools_disabled() && !request.tools.is_empty() {
                instruction.push_str(" Function calls still use the tool-call channel; this JSON requirement applies to your final text answer after any necessary tool results.");
            }
            texts.push(instruction);
        }
    }
    texts
}

/// Render the Harmony prompt for `request` as of `date` (`YYYY-MM-DD`).
pub fn render_at(
    request: &CreateRequest,
    date: &str,
    sentinel_markers: bool,
) -> Result<String, String> {
    render_dated(request, Some(date), sentinel_markers)
}

/// As [`render_at`]; without a date the system message has no `Current date:` line.
pub fn render_dated(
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
