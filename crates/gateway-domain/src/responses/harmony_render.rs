//! The Harmony prompt of a gpt-oss request: the developer message from the request's constraints, the tools, and the
//! rendering through `leleka-harmony`. The date comes from the caller.

use crate::responses::effort::reasoning_effort;
use crate::responses::harmony_conversation::{conversation, harmony_effort};
use crate::responses::request::{CreateRequest, TextFormat};
use leleka_gateway_text::response_tools::Catalog;
use leleka_harmony::{Message, RenderOptions, Role, Tool};
use serde_json::Value;

const JSON_OBJECT_INSTRUCTION: &str = "Return exactly one JSON object as your final text response. \
Do not add Markdown fences or commentary.";
const JSON_SCHEMA_INSTRUCTION: &str = "Return exactly one JSON object matching this JSON Schema as your final text \
response. Do not add Markdown fences or commentary.\nJSON Schema: ";
const FUNCTION_CALLS_STILL_USE_TOOLS: &str = " Function calls still use the tool-call channel; this JSON \
requirement applies to your final text answer after any necessary tool results.";

/// Instruction texts for the developer message: the request's instructions, then the constraints that
/// `tool_choice`, `parallel_tool_calls` and `text.format` put on this response.
pub fn instruction_texts(request: &CreateRequest) -> Vec<String> {
    let mut texts = Vec::new();
    if let Some(instructions) = &request.instructions {
        texts.push(instructions.clone());
    }
    push_tool_constraints(request, &mut texts);
    if let Some(instruction) = text_format_instruction(request) {
        texts.push(instruction);
    }
    texts
}

/// What `tool_choice` and `parallel_tool_calls` put on this response.
fn push_tool_constraints(request: &CreateRequest, texts: &mut Vec<String>) {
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
}

/// What `text.format` puts on the final text answer; none for plain text.
fn text_format_instruction(request: &CreateRequest) -> Option<String> {
    let options = request.text.as_ref()?;
    let mut instruction = match &options.format {
        TextFormat::Text => return None,
        TextFormat::JsonObject => JSON_OBJECT_INSTRUCTION.to_owned(),
        TextFormat::JsonSchema { schema, .. } => format!("{JSON_SCHEMA_INSTRUCTION}{schema}"),
    };
    if !request.tools_disabled() && !request.tools.is_empty() {
        instruction.push_str(FUNCTION_CALLS_STILL_USE_TOOLS);
    }
    Some(instruction)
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
    let tools = harmony_tools(request)?;
    let mut options = RenderOptions::new(date.unwrap_or_default());
    options.omit_date = date.is_none();
    options.sentinel_markers = sentinel_markers;
    options.reasoning_effort =
        harmony_effort(reasoning_effort(request).map_err(|(_, message)| message.to_owned())?)
            .to_owned();
    leleka_harmony::render(&messages, &tools, &options).map_err(|e| e.to_string())
}

/// The declared tools as Harmony tools; none when the request disables tools.
fn harmony_tools(request: &CreateRequest) -> Result<Vec<Tool>, String> {
    if request.tools_disabled() {
        return Ok(Vec::new());
    }
    Ok(Catalog::new(&request.tools)?
        .flat
        .iter()
        .map(harmony_tool)
        .collect::<Result<_, &'static str>>()?)
}

fn harmony_tool(tool: &Value) -> Result<Tool, &'static str> {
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
}
