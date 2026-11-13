//! Building the tool plan of a request: content, call identity, ids and the size-counting writer.

use super::{
    Choice, Count, Effort, ITEM_LIMIT, Message, REQUEST_LIMIT, Role, ToolPlan, ToolPolicy, Value, Write, fields,
    history, io, json,
};

impl Write for Count {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .filter(|size| *size <= REQUEST_LIMIT)
            .ok_or_else(|| io::Error::other("request_limit"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

const REQUEST_FIELDS: [&str; 19] = [
    "model",
    "input",
    "instructions",
    "stream",
    "max_output_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "penalty_last_n",
    "seed",
    "store",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "text",
];

type Object = serde_json::Map<String, Value>;

pub fn prepare(request: &Value) -> Result<ToolPlan, &'static str> {
    let object = request_object(request)?;
    let sampling = crate::runtime_sampling::from_json(object)?;
    check_text_format(object)?;
    let cap = output_limit(object)?;
    let (tools, parallel) = request_tools(object)?;
    let policy = ToolPolicy::new(tools, object.get("tool_choice"), parallel)?;
    let owned = conversation(object, &policy, !tools.is_empty(), parallel)?;
    let prompt = render_prompt(&policy, &owned)?;
    Ok(ToolPlan {
        prompt,
        max_output_tokens: cap as u32,
        policy,
        sampling,
    })
}

/// The request object: bounded in size, only known fields, a model, no streaming type or store surprises.
fn request_object(request: &Value) -> Result<&Object, &'static str> {
    serde_json::to_writer(Count(0), request).map_err(|_| "request_limit")?;
    let object = fields(request, &REQUEST_FIELDS)?;
    if request["model"].as_str().is_none_or(str::is_empty) {
        return Err("model_required");
    }
    if object.get("stream").is_some_and(|v| !v.is_boolean()) {
        return Err("invalid_stream");
    }
    if object
        .get("store")
        .is_some_and(|v| v != &Value::Bool(false))
    {
        return Err("unsupported_sampling_or_store");
    }
    Ok(object)
}

fn check_text_format(object: &Object) -> Result<(), &'static str> {
    if object
        .get("text")
        .is_some_and(|v| v != &json!({"format":{"type":"text"}}))
    {
        return Err("unsupported_text_format");
    }
    Ok(())
}

fn output_limit(object: &Object) -> Result<u64, &'static str> {
    let cap = object
        .get("max_output_tokens")
        .map(|v| v.as_u64().ok_or("invalid_output_limit"))
        .transpose()?
        .unwrap_or(256);
    if !(1..=4096).contains(&cap) {
        return Err("invalid_output_limit");
    }
    Ok(cap)
}

fn request_tools(object: &Object) -> Result<(&[Value], bool), &'static str> {
    let tools = object
        .get("tools")
        .map(|v| v.as_array().ok_or("invalid_tools"))
        .transpose()?
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let parallel = object
        .get("parallel_tool_calls")
        .map(|v| v.as_bool().ok_or("invalid_parallel_tool_calls"))
        .transpose()?
        .unwrap_or(true);
    Ok((tools, parallel))
}

/// The system messages of the request followed by the replayed input history.
fn conversation(
    object: &Object,
    policy: &ToolPolicy,
    has_tools: bool,
    parallel: bool,
) -> Result<Vec<(Role, String)>, &'static str> {
    let mut owned = Vec::new();
    if let Some(instructions) = object.get("instructions") {
        owned.push((Role::System, instructions_text(instructions)?));
    }
    if let Some(instruction) = policy.choice_instruction() {
        owned.push((Role::System, instruction));
    }
    if !parallel && has_tools {
        owned.push((
            Role::System,
            "Call at most one tool in this response.".to_owned(),
        ));
    }
    history(
        object.get("input").ok_or("input_required")?,
        policy,
        &mut owned,
    )?;
    Ok(owned)
}

fn instructions_text(instructions: &Value) -> Result<String, &'static str> {
    Ok(instructions
        .as_str()
        .ok_or("invalid_instructions")?
        .to_owned())
}

fn render_prompt(policy: &ToolPolicy, owned: &[(Role, String)]) -> Result<String, &'static str> {
    let messages = owned
        .iter()
        .map(|(role, content)| Message {
            role: *role,
            content,
            reasoning: None,
            parts: None,
        })
        .collect::<Vec<_>>();
    let flat = if matches!(policy.choice, Choice::None) {
        &[][..]
    } else {
        &policy.catalog.flat[..]
    };
    let prompt = crate::runtime_prompt::render_with_tools(&messages, Effort::None, flat)
        .map_err(|_| "prompt template rendering failed")?;
    if prompt.len() > REQUEST_LIMIT {
        return Err("prompt_limit");
    }
    Ok(prompt)
}

/// A tool-history part must be a text part of the right direction and carry no output metadata.
fn part_text(part: &Value, output: bool) -> Result<&str, &'static str> {
    fields(part, &["type", "text", "annotations", "logprobs"])?;
    for key in ["annotations", "logprobs"] {
        if part.get(key).is_some_and(|metadata| {
            part["type"] != "output_text"
                || metadata.as_array().is_none_or(|items| !items.is_empty())
        }) {
            return Err("unsupported_output_metadata");
        }
    }
    if !matches!(part["type"].as_str(), Some("input_text" | "output_text"))
        || (output && part["type"] != "input_text")
    {
        return Err("unsupported_content");
    }
    part["text"].as_str().ok_or("invalid_text")
}

pub(super) fn content(value: &Value, output: bool) -> Result<String, &'static str> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_owned());
    }
    let parts = value.as_array().ok_or("invalid_content")?;
    if parts.len() > ITEM_LIMIT {
        return Err("content_limit");
    }
    let mut text = String::new();
    for (index, part) in parts.iter().enumerate() {
        let piece = part_text(part, output)?;
        if output && index > 0 {
            text.push('\n');
        }
        text.push_str(piece);
    }
    Ok(text)
}
pub(super) fn valid_id(value: &Value) -> Result<&str, &'static str> {
    let id = value.as_str().ok_or("call_id_required")?;
    if id.is_empty() || id.len() > 256 || !id.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("invalid_call_id");
    }
    Ok(id)
}
