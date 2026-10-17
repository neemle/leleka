//! The Harmony prompt of a gpt-oss request: the Responses `instructions`, `input` items, tools and
//! `tool_choice` become the conversation that `leleka_harmony::render` turns into the model's prompt.
//!
//! This mirrors `render_request_prompt` (the Qwen path): the same validation of replayed items and the
//! same instruction sentences for forced, required, allowed and sequential tool use and for structured
//! output. Keep the two in step. Differences that come from the format: instructions go to the single
//! developer message; reasoning of earlier turns is not replayed (the template drops it), except for a
//! tool-call message where the template keeps it; custom tools are not supported.

use leleka_harmony::{Message, RenderOptions, Role, Tool, ToolCall};
use serde_json::Value;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use super::{CreateRequest, Effort, TextFormat, reasoning_effort};
use crate::response_tools::{Catalog, alias};

/// `YYYY-MM-DD` (UTC) for a count of seconds since the Unix epoch.
pub(super) fn civil_date(seconds: u64) -> String {
    // days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's algorithm)
    let days = (seconds / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// What the system message says about the date (`prompt_date` in the config, `STRATA_PROMPT_DATE`).
///
/// The gpt-oss template writes `Current date: YYYY-MM-DD`, so the date is part of the prefix that a worker's cache
/// is matched on: with `Utc` (the default) every cache misses after it once a day, at midnight UTC. `Fixed` pins a
/// date, and `None` leaves the line out (experimental: the model is trained with it) for clients that give the date
/// as a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptDate {
    Utc,
    None,
    Fixed(String),
}

impl PromptDate {
    /// `utc`, `none` or a date `YYYY-MM-DD`.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim() {
            "utc" => Ok(Self::Utc),
            "none" => Ok(Self::None),
            date => {
                let parts: Vec<&str> = date.split('-').collect();
                let number = |part: &str, digits: usize| {
                    (part.len() == digits && part.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| part.parse::<u32>().ok())
                        .flatten()
                };
                if let [year, month, day] = parts[..]
                    && let (Some(year), Some(month), Some(day)) =
                        (number(year, 4), number(month, 2), number(day, 2))
                    && (1..=12).contains(&month)
                    && (1..=days_in_month(year, month)).contains(&day)
                {
                    return Ok(Self::Fixed(date.to_owned()));
                }
                Err(format!(
                    "prompt_date must be utc, none or a date YYYY-MM-DD, not {text:?}"
                ))
            }
        }
    }
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

static PROMPT_DATE: OnceLock<PromptDate> = OnceLock::new();

/// Choose the date mode for the rest of the process (once, at start; later calls are ignored).
pub fn set_prompt_date(mode: PromptDate) {
    let _ = PROMPT_DATE.set(mode);
}

fn today() -> String {
    civil_date(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    )
}

/// Instruction texts for the developer message: the request's instructions, then the constraints that
/// `tool_choice`, `parallel_tool_calls` and `text.format` put on this response.
fn instruction_texts(request: &CreateRequest) -> Vec<String> {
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

fn message_text(item: &Value) -> Result<String, String> {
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

fn reasoning_text(item: &Value) -> Result<String, String> {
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

fn output_text(item: &Value) -> Result<String, String> {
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

/// The conversation of `request` (without the developer message) and any instruction messages found
/// in the input.
fn conversation(request: &CreateRequest) -> Result<(Vec<Message>, Vec<String>), String> {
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

fn harmony_effort(effort: Effort) -> &'static str {
    match effort {
        Effort::None | Effort::Low => "low",
        Effort::Medium => "medium",
        Effort::High | Effort::XHigh => "high",
    }
}

/// Render the Harmony prompt for `request` as of `date` (`YYYY-MM-DD`).
#[cfg(test)]
pub(super) fn render_at(
    request: &CreateRequest,
    date: &str,
    sentinel_markers: bool,
) -> Result<String, String> {
    render_dated(request, Some(date), sentinel_markers)
}

/// As [`render_at`]; without a date the system message has no `Current date:` line.
fn render_dated(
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
pub(super) fn render(request: &CreateRequest) -> Result<String, String> {
    match PROMPT_DATE.get().unwrap_or(&PromptDate::Utc) {
        PromptDate::Utc => render_dated(request, Some(&today()), true),
        PromptDate::Fixed(date) => render_dated(request, Some(date), true),
        PromptDate::None => render_dated(request, None, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(super) fn request(body: Value) -> CreateRequest {
        let mut value = json!({"model": "gpt-oss"});
        value
            .as_object_mut()
            .unwrap()
            .extend(body.as_object().unwrap().clone());
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn dates_are_civil_utc() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(951_782_400), "2000-02-29");
        assert_eq!(civil_date(1_760_400_000), "2025-10-14");
        assert_eq!(civil_date(1_791_936_000 + 86_399), "2026-10-14");
        assert_eq!(civil_date(4_102_444_799), "2099-12-31");
    }

    #[test]
    fn a_plain_question_renders_the_harmony_prompt() {
        let prompt = render_at(&request(json!({"input": "Hi"})), "2026-10-14", false).unwrap();
        assert_eq!(
            prompt,
            "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-10-14\n\nReasoning: high\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>Hi<|end|><|start|>assistant"
        );
    }

    #[test]
    fn instructions_effort_and_constraints_go_to_the_developer_message() {
        let prompt = render_at(
            &request(json!({
                "instructions": "Be brief.",
                "reasoning": {"effort": "low"},
                "input": [
                    {"role": "developer", "content": "Prefer SI units."},
                    {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}
                ],
                "parallel_tool_calls": false,
                "tools": [{"type": "function", "name": "f", "description": "F.", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}}]
            })),
            "2026-10-14",
            false,
        )
        .unwrap();
        assert!(prompt.contains("Reasoning: low"));
        assert!(prompt.contains("<|start|>developer<|message|># Instructions\n\nBe brief.\n\nUse at most one tool call in this response.\n\nPrefer SI units.\n\n# Tools\n\n## functions\n\nnamespace functions {\n\n// F.\ntype f = (_: {\na: string\n}) => any;\n\n} // namespace functions<|end|>"));
        assert!(prompt.ends_with("<|start|>user<|message|>Hi<|end|><|start|>assistant"));
    }

    #[test]
    fn a_tool_round_trip_with_reasoning_is_replayed_in_harmony_form() {
        let prompt = render_at(
            &request(json!({
                "tools": [{"type": "function", "name": "lookup", "description": "Look up.", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}],
                "input": [
                    {"role": "user", "content": "Find x"},
                    {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need lookup."}]},
                    {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{\"q\":\"x\"}"},
                    {"type": "function_call_output", "call_id": "c1", "output": "found"}
                ]
            })),
            "2026-10-14",
            false,
        )
        .unwrap();
        assert!(prompt.ends_with("<|start|>user<|message|>Find x<|end|><|start|>assistant<|channel|>analysis<|message|>Need lookup.<|end|><|start|>assistant to=functions.lookup<|channel|>commentary json<|message|>{\"q\": \"x\"}<|call|><|start|>functions.lookup to=assistant<|channel|>commentary<|message|>\"found\"<|end|><|start|>assistant"));
    }

    #[test]
    fn parallel_calls_become_sequential_call_and_output_pairs_in_call_order() {
        let prompt = render_at(
            &request(json!({
                "tools": [{"type": "function", "name": "a", "description": "A.", "parameters": {"type": "object"}}, {"type": "function", "name": "b", "description": "B.", "parameters": {"type": "object"}}],
                "input": [
                    {"role": "user", "content": "Both"},
                    {"type": "function_call", "call_id": "1", "name": "a", "arguments": "{}"},
                    {"type": "function_call", "call_id": "2", "name": "b", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "2", "output": "B-out"},
                    {"type": "function_call_output", "call_id": "1", "output": "A-out"}
                ]
            })),
            "2026-10-14",
            false,
        )
        .unwrap();
        let a = prompt.find("to=functions.a<|channel|>").unwrap();
        let b = prompt.find("to=functions.b<|channel|>").unwrap();
        assert!(a < b);
        assert!(prompt.contains("<|start|>functions.a to=assistant<|channel|>commentary<|message|>\"A-out\"<|end|><|start|>assistant to=functions.b"));
        assert!(prompt.contains("<|start|>functions.b to=assistant<|channel|>commentary<|message|>\"B-out\"<|end|><|start|>assistant"));
    }

    #[test]
    fn invalid_transcripts_are_refused_like_the_qwen_path() {
        for (body, reason) in [
            (
                json!({"input": [{"role": "assistant", "content": "x"}]}),
                "final user",
            ),
            (
                json!({"input": [{"role": "user", "content": "x"}, {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"}]}),
                "all tool outputs",
            ),
            (
                json!({"input": [{"type": "function_call_output", "call_id": "c", "output": "x"}]}),
                "unresolved",
            ),
            (
                json!({"input": [{"type": "custom_tool_call", "call_id": "c", "name": "f", "input": "x"}]}),
                "custom",
            ),
            (
                json!({"input": [{"role": "user", "content": "x"}, {"type": "function_call", "call_id": "c", "name": "bad name", "arguments": "{}"}]}),
                "ASCII letters",
            ),
            (
                json!({"input": [{"role": "user", "content": "x"}, {"type": "function_call", "call_id": "c", "name": "f", "arguments": "[1]"}]}),
                "object",
            ),
            (
                json!({"input": [{"role": "user", "content": "x"}, {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "t"}]}]}),
                "reasoning replay",
            ),
            (json!({"input": 5}), "input must be"),
        ] {
            let error = render_at(&request(body.clone()), "2026-10-14", false).unwrap_err();
            assert!(error.contains(reason), "{body}: {error}");
        }
    }
}

#[cfg(test)]
mod prompt_date_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_date_mode_is_utc_none_or_a_real_date() {
        assert_eq!(PromptDate::parse("utc"), Ok(PromptDate::Utc));
        assert_eq!(PromptDate::parse(" none "), Ok(PromptDate::None));
        assert_eq!(
            PromptDate::parse("2026-10-17"),
            Ok(PromptDate::Fixed("2026-10-17".into()))
        );
        assert!(PromptDate::parse("2024-02-29").is_ok());
        for bad in [
            "",
            "today",
            "2026-13-01",
            "2026-02-29",
            "2026-00-10",
            "2026-4-1",
            "26-04-01",
            "2026-04-31",
            "2026/04/01",
            "2026-04-01x",
        ] {
            assert!(PromptDate::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn without_a_date_only_that_line_is_missing_from_the_prompt() {
        let request = super::tests::request(json!({"input": "Hi", "instructions": "Be brief."}));
        let with = render_at(&request, "2026-10-14", true).unwrap();
        let without = render_dated(&request, None, true).unwrap();
        assert!(with.contains("Current date: 2026-10-14\n\n"));
        assert!(!without.contains("Current date"));
        assert_eq!(with.replace("Current date: 2026-10-14\n", ""), without);
        // two requests on different days now give the same prefix
        let tomorrow = render_at(&request, "2026-10-15", true).unwrap();
        assert_ne!(with, tomorrow);
    }
}
