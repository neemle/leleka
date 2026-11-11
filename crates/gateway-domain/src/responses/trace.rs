//! The Responses object and its event stream, built from a request, the output items and the usage.

use crate::responses::output::{OutputItem, Usage};
use crate::responses::request::CreateRequest;
use crate::responses::trace_items::ItemWriter;
use serde_json::{Value, json};

#[derive(Debug)]
pub struct ResponseTrace {
    pub response: Value,
    pub events: Vec<Value>,
}

#[derive(Default)]
pub(super) struct Emitter {
    events: Vec<Value>,
}

/// The identity, the timestamps and the kind of end of one response.
#[derive(Clone, Copy)]
pub(super) struct Stamp<'a> {
    pub(super) id: &'a str,
    created_at: u64,
    completed_at: u64,
    pub(super) incomplete: bool,
}

impl<'a> Stamp<'a> {
    fn new(id: &'a str, created_at: u64, completed_at: u64, incomplete: bool) -> Self {
        Self {
            id,
            created_at,
            completed_at,
            incomplete,
        }
    }

    fn terminal_event(&self) -> &'static str {
        if self.incomplete {
            "response.incomplete"
        } else {
            "response.completed"
        }
    }
}

/// The id of a response and the times it was created and completed (Unix seconds).
#[derive(Clone, Copy, Debug)]
pub struct ResponseIdentity<'a> {
    pub id: &'a str,
    pub created_at: u64,
    pub completed_at: u64,
}

impl<'a> ResponseIdentity<'a> {
    /// The identity of response `id`, created and completed at the given Unix seconds.
    pub fn new(id: &'a str, created_at: u64, completed_at: u64) -> Self {
        Self {
            id,
            created_at,
            completed_at,
        }
    }
}

impl ResponseTrace {
    pub fn build_with_terminal(
        request: &CreateRequest,
        items: &[OutputItem],
        usage: Usage,
        identity: ResponseIdentity<'_>,
        incomplete: bool,
    ) -> Result<Self, String> {
        let ResponseIdentity {
            id,
            created_at,
            completed_at,
        } = identity;
        let stamp = Stamp::new(id, created_at, completed_at, incomplete);
        validate_inputs(request, items, &usage, stamp)?;
        let mut response = initial_response(request, stamp)?;
        let mut emitter = Emitter::default();
        emitter.push("response.created", json!({"response": response}));
        emitter.push("response.in_progress", json!({"response": response}));
        let mut writer = ItemWriter::new(&request.tools, stamp, emitter, items.len())?;
        for (index, item) in items.iter().enumerate() {
            writer.write(index, item)?;
        }
        writer.check_text_format(request)?;
        let (mut emitter, output) = writer.into_parts();
        let total_tokens = total_tokens(&usage)?;
        fill_final_response(&mut response, output, &usage, total_tokens, stamp);
        emitter.push(stamp.terminal_event(), json!({"response": response}));
        Ok(Self::from_parts(response, emitter))
    }

    fn from_parts(response: Value, emitter: Emitter) -> Self {
        Self {
            response,
            events: emitter.events,
        }
    }
}

/// The checks that need only the request, the items, the identity and the usage.
fn validate_inputs(
    request: &CreateRequest,
    items: &[OutputItem],
    usage: &Usage,
    stamp: Stamp<'_>,
) -> Result<(), String> {
    validate_request(request)?;
    validate_calls(request, items, stamp.incomplete)?;
    if items.is_empty() {
        return Err("a completed response needs an output item".to_owned());
    }
    validate_identity(stamp)?;
    if usage.cached_tokens > usage.input_tokens || usage.reasoning_tokens > usage.output_tokens {
        return Err("usage detail counters exceed their parent count".to_owned());
    }
    Ok(())
}

fn validate_request(request: &CreateRequest) -> Result<(), String> {
    request
        .validate()
        .map_err(|(param, message)| format!("{param}: {message}"))
}

/// The function calls among the items must be declared, within the count limit, and present when required.
fn validate_calls(
    request: &CreateRequest,
    items: &[OutputItem],
    incomplete: bool,
) -> Result<(), String> {
    let mut call_count = 0;
    for item in items {
        if let OutputItem::FunctionCall { name, .. } = item {
            call_count += 1;
            request.validate_tool_name(name)?;
        }
    }
    request.validate_tool_count(call_count)?;
    if !incomplete && request.tools_required() && call_count == 0 {
        return Err("required tool choice produced no tool call".into());
    }
    Ok(())
}

fn validate_identity(stamp: Stamp<'_>) -> Result<(), String> {
    let id = stamp.id;
    if !id.starts_with("resp_")
        || id.len() <= 5
        || !id[5..]
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        || stamp.completed_at < stamp.created_at
    {
        return Err("invalid response identity or timestamps".to_owned());
    }
    Ok(())
}

/// The `in_progress` response object the first two events carry.
fn initial_response(request: &CreateRequest, stamp: Stamp<'_>) -> Result<Value, String> {
    let text = request
        .text
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|error| error.to_string())?
        .unwrap_or_else(|| json!({"format": {"type": "text"}}));
    Ok(response_object(request, stamp, text))
}

fn response_object(request: &CreateRequest, stamp: Stamp<'_>, text: Value) -> Value {
    json!({
        "id": stamp.id,
        "object": "response",
        "created_at": stamp.created_at,
        "status": "in_progress",
        "error": null,
        "incomplete_details": null,
        "instructions": request.instructions,
        "max_output_tokens": request.max_output_tokens,
        "model": request.model,
        "output": [],
        "parallel_tool_calls": request.parallel_tool_calls.unwrap_or(true),
        "previous_response_id": request.previous_response_id,
        "reasoning": request.reasoning.clone().unwrap_or_else(|| json!({"effort": null, "summary": null})),
        "store": request.store.unwrap_or(true),
        "temperature": request.temperature.unwrap_or(0.0),
        "text": text,
        "tool_choice": request.tool_choice.clone().unwrap_or_else(|| json!("auto")),
        "tools": request.tools,
        "top_p": request.top_p.unwrap_or(1.0),
        "truncation": request.truncation.as_deref().unwrap_or("disabled"),
        "usage": null,
        "user": null,
        "metadata": request.metadata.clone().unwrap_or_default(),
    })
}

fn total_tokens(usage: &Usage) -> Result<u64, String> {
    usage
        .input_tokens
        .checked_add(usage.output_tokens)
        .ok_or_else(|| "total token count overflows u64".to_owned())
}

/// The response object after the last item: status, output and usage.
fn fill_final_response(
    response: &mut Value,
    output: Vec<Value>,
    usage: &Usage,
    total_tokens: u64,
    stamp: Stamp<'_>,
) {
    response["status"] = json!(if stamp.incomplete {
        "incomplete"
    } else {
        "completed"
    });
    if stamp.incomplete {
        response["incomplete_details"] = json!({"reason": "max_output_tokens"});
    } else {
        response["completed_at"] = json!(stamp.completed_at);
    }
    response["output"] = json!(output);
    response["usage"] = json!({
        "input_tokens": usage.input_tokens,
        "input_tokens_details": {"cached_tokens": usage.cached_tokens},
        "output_tokens": usage.output_tokens,
        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
        "total_tokens": total_tokens,
    });
}

impl ResponseTrace {
    pub fn sse_frames(&self) -> Vec<String> {
        self.events
            .iter()
            .map(|event| {
                format!(
                    "event: {}\ndata: {}\n\n",
                    event["type"].as_str().unwrap_or("error"),
                    event
                )
            })
            .collect()
    }
}

impl ResponseTrace {
    pub fn build(
        request: &CreateRequest,
        items: &[OutputItem],
        usage: Usage,
        identity: ResponseIdentity<'_>,
    ) -> Result<Self, String> {
        Self::build_with_terminal(request, items, usage, identity, false)
    }
}

pub fn text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

impl Emitter {
    pub(super) fn push(&mut self, kind: &'static str, fields: Value) {
        let mut fields = fields
            .as_object()
            .cloned()
            .expect("event fields are an object");
        fields.insert("type".to_owned(), json!(kind));
        fields.insert("sequence_number".to_owned(), json!(self.events.len()));
        self.events.push(Value::Object(fields));
    }
}
