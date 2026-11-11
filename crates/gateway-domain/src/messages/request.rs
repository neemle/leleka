//! The Anthropic Messages request (text, pictures and client tools) as a Responses request.

use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    model: String,
    max_tokens: u32,
    messages: Vec<Message>,
    system: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Vec<Tool>,
    tool_choice: Option<Choice>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    thinking: Option<Value>,
    stop_sequences: Option<Vec<String>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountRequest {
    model: String,
    messages: Vec<Message>,
    system: Option<Value>,
    #[serde(default)]
    tools: Vec<Tool>,
    tool_choice: Option<Choice>,
    thinking: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Value,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tool {
    name: String,
    description: Option<String>,
    input_schema: Value,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice {
    #[serde(rename = "type")]
    kind: String,
    name: Option<String>,
    disable_parallel_tool_use: Option<bool>,
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Block {
    Text {
        text: String,
    },
    /// `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}` or a `url` source.
    Image {
        source: Value,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default = "empty_tool_result")]
        content: Value,
        is_error: Option<bool>,
    },
}
/// A text block or a picture's source, in a user turn.
enum Piece {
    Text(String),
    Image(String),
}

impl CountRequest {
    pub fn into_responses(self) -> Result<Value, String> {
        // Use the serving converter, including its exact tool/history validation.
        // This output limit is only for native request validation; no GEN is sent.
        Request {
            model: self.model,
            max_tokens: 1,
            messages: self.messages,
            system: self.system,
            stream: false,
            tools: self.tools,
            tool_choice: self.tool_choice,
            temperature: None,
            top_p: None,
            thinking: self.thinking,
            stop_sequences: None,
        }
        .into_responses()
        .map(|(value, _)| value)
    }
}
pub fn empty_tool_result() -> Value {
    Value::String(String::new())
}
pub fn blocks(value: Value) -> Result<Vec<Block>, String> {
    match value {
        Value::String(text) => Ok(vec![Block::Text { text }]),
        Value::Array(items) => items
            .into_iter()
            .map(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
            .collect(),
        _ => Err("content must be a text string or supported blocks".into()),
    }
}
pub fn text_only(value: Value) -> Result<String, String> {
    let mut text = Vec::new();
    for block in blocks(value)? {
        match block {
            Block::Text { text: t } => text.push(t),
            _ => return Err("only text blocks are supported here".into()),
        }
    }
    Ok(text.join("\n"))
}
impl Request {
    pub fn into_responses(self) -> Result<(Value, bool), String> {
        self.check_subset()?;
        let turns = merge_turns(self.messages)?;
        let mut input = Vec::new();
        for (role, parts) in turns {
            turn_input(&role, parts, &mut input)?;
        }
        let tools = tool_values(self.tools);
        let mut r = json!({"model":self.model,"input":input,"max_output_tokens":self.max_tokens,
            "stream":self.stream,"store":false,"reasoning":{"effort":"none"},"tools":tools});
        if let Some(choice) = self.tool_choice {
            apply_tool_choice(&mut r, choice)?;
        }
        if let Some(system) = self.system {
            r["instructions"] = json!(text_only(system)?);
        }
        apply_sampling(&mut r, self.temperature, self.top_p)?;
        Ok((r, self.stream))
    }

    fn check_subset(&self) -> Result<(), String> {
        if self
            .thinking
            .as_ref()
            .is_some_and(|v| *v != json!({"type":"disabled"}))
        {
            return Err("only disabled thinking is supported".into());
        }
        if self.stop_sequences.as_ref().is_some_and(|s| !s.is_empty()) {
            return Err("custom stop_sequences are not supported".into());
        }
        if self.messages.first().is_some_and(|m| m.role != "user")
            || self.messages.last().is_some_and(|m| m.role != "user")
        {
            return Err("this subset requires first and last user messages; assistant prefill is unsupported".into());
        }
        Ok(())
    }
}

/// The messages as turns: consecutive messages of one role are one turn.
fn merge_turns(messages: Vec<Message>) -> Result<Vec<(String, Vec<Block>)>, String> {
    let mut turns: Vec<(String, Vec<Block>)> = Vec::new();
    for message in messages {
        if !matches!(message.role.as_str(), "user" | "assistant") {
            return Err("messages role must be user or assistant; use top-level system".into());
        }
        let parts = blocks(message.content)?;
        if parts.is_empty() {
            return Err("message content must not be empty".into());
        }
        if let Some((role, previous)) = turns.last_mut()
            && *role == message.role
        {
            previous.extend(parts);
        } else {
            turns.push((message.role, parts));
        }
    }
    Ok(turns)
}

/// The Responses input items of one turn.
fn turn_input(role: &str, parts: Vec<Block>, input: &mut Vec<Value>) -> Result<(), String> {
    // Text and pictures of the turn in the order they came; a picture-free run is one text message.
    let mut run: Vec<Piece> = Vec::new();
    for part in parts {
        push_block(role, part, &mut run, input)?;
    }
    flush_run(&mut run, role, input);
    Ok(())
}

fn push_block(
    role: &str,
    part: Block,
    run: &mut Vec<Piece>,
    input: &mut Vec<Value>,
) -> Result<(), String> {
    match part {
        Block::Text { text } => run.push(Piece::Text(text)),
        Block::Image { source } if role == "user" => run.push(image_piece(&source)),
        Block::Image { .. } => return Err("images belong to user messages".into()),
        tool => return push_tool_block(role, tool, run, input),
    }
    Ok(())
}

/// A picture of a user turn, by the source the serving policy reads it from.
fn image_piece(source: &Value) -> Piece {
    let block = json!({"type":"image","source":source});
    Piece::Image(leleka_serving_policy::vision::image_source(&block))
}

/// A tool use (assistant turns) or a tool result (user turns); either ends the run of text and pictures.
fn push_tool_block(
    role: &str,
    part: Block,
    run: &mut Vec<Piece>,
    input: &mut Vec<Value>,
) -> Result<(), String> {
    match part {
        Block::ToolUse {
            id,
            name,
            input: arguments,
        } if role == "assistant" => {
            flush_run(run, role, input);
            push_tool_use(input, id, name, arguments)
        }
        Block::ToolResult {
            tool_use_id,
            content,
            is_error,
        } if role == "user" => {
            flush_run(run, role, input);
            push_tool_result(input, tool_use_id, content, is_error)
        }
        _ => Err("tool_use belongs to assistant; tool_result belongs to user".into()),
    }
}

fn push_tool_use(
    input: &mut Vec<Value>,
    id: String,
    name: String,
    arguments: Value,
) -> Result<(), String> {
    if !arguments.is_object() {
        return Err("tool_use.input must be an object".into());
    }
    input.push(
        json!({"type":"function_call","call_id":id,"name":name,"arguments":arguments.to_string()}),
    );
    Ok(())
}

fn push_tool_result(
    input: &mut Vec<Value>,
    tool_use_id: String,
    content: Value,
    is_error: Option<bool>,
) -> Result<(), String> {
    let text = text_only(content)?;
    // The local template has text tool outputs, not a separate error bit.
    // Keep the bit and exact normalized content together in the tool role, as
    // `{"content":...,"is_error":true}`: sorted keys, the oracle's bytes
    // (`scripts/smoke-messages.py`), whatever serde_json's `preserve_order` says.
    let output = if is_error == Some(true) {
        crate::json_order::error_result_text(&text)
    } else {
        text
    };
    input.push(json!({"type":"function_call_output","call_id":tool_use_id,"output":output}));
    Ok(())
}

/// Ends the run of text and pictures: one message with the parts in order when a picture is among them (as
/// serve/frontend.py `_parts_of`, no separator), else one text message.
fn flush_run(run: &mut Vec<Piece>, role: &str, input: &mut Vec<Value>) {
    if run.is_empty() {
        return;
    }
    if run.iter().any(|piece| matches!(piece, Piece::Image(_))) {
        let content: Vec<Value> = run
            .drain(..)
            .map(|piece| match piece {
                Piece::Text(text) => json!({"type":"input_text","text":text}),
                Piece::Image(source) => json!({"type":"input_image","image_url":source}),
            })
            .collect();
        input.push(json!({"role":role,"content":content}));
    } else {
        let text: Vec<String> = run
            .drain(..)
            .filter_map(|piece| match piece {
                Piece::Text(text) => Some(text),
                Piece::Image(_) => None,
            })
            .collect();
        input.push(json!({"role":role,"content":text.join("\n")}));
    }
}

fn tool_values(tools: Vec<Tool>) -> Vec<Value> {
    tools
        .into_iter()
        .map(|t| {
            let mut v = json!({"type":"function","name":t.name,"parameters":t.input_schema});
            if let Some(description) = t.description {
                v["description"] = json!(description);
            }
            v
        })
        .collect()
}

fn apply_tool_choice(r: &mut Value, choice: Choice) -> Result<(), String> {
    r["tool_choice"] = match choice.kind.as_str() {
        "auto" | "none" | "any" if choice.name.is_none() => {
            json!(if choice.kind == "any" {
                "required"
            } else {
                &choice.kind
            })
        }
        "tool" => {
            json!({"type":"function","name":choice.name.ok_or("tool choice requires name")?})
        }
        _ => return Err("unsupported tool_choice".into()),
    };
    if let Some(disabled) = choice.disable_parallel_tool_use {
        r["parallel_tool_calls"] = json!(!disabled);
    }
    Ok(())
}

fn apply_sampling(
    r: &mut Value,
    temperature: Option<f64>,
    top_p: Option<f64>,
) -> Result<(), String> {
    if let Some(v) = temperature {
        if !(0.0..=1.0).contains(&v) {
            return Err("temperature must be in 0..1".into());
        }
        r["temperature"] = json!(v);
    }
    if let Some(v) = top_p {
        r["top_p"] = json!(v);
    }
    Ok(())
}
