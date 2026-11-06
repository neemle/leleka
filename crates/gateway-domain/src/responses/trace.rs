//! The Responses object and its event stream, built from a request, the output items and the usage.

use crate::responses::output::{OutputItem, Usage};
use crate::responses::request::CreateRequest;
use crate::responses::schema::reject_remote_refs;
use crate::responses::validate::validate_text_format;
use leleka_gateway_text::response_tools::{self, Catalog};
use serde_json::{Value, json};
use std::collections::HashSet;

#[derive(Debug)]
pub struct ResponseTrace {
    pub response: Value,
    pub events: Vec<Value>,
}

#[derive(Default)]
struct Emitter {
    events: Vec<Value>,
}

impl ResponseTrace {
    pub fn build_with_terminal(
        request: &CreateRequest,
        items: &[OutputItem],
        usage: Usage,
        id: &str,
        created_at: u64,
        completed_at: u64,
        incomplete: bool,
    ) -> Result<Self, String> {
        request
            .validate()
            .map_err(|(param, message)| format!("{param}: {message}"))?;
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
        if items.is_empty() {
            return Err("a completed response needs an output item".to_owned());
        }
        if !id.starts_with("resp_")
            || id.len() <= 5
            || !id[5..]
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
            || completed_at < created_at
        {
            return Err("invalid response identity or timestamps".to_owned());
        }
        if usage.cached_tokens > usage.input_tokens || usage.reasoning_tokens > usage.output_tokens
        {
            return Err("usage detail counters exceed their parent count".to_owned());
        }
        let text = request
            .text
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(|error| error.to_string())?
            .unwrap_or_else(|| json!({"format": {"type": "text"}}));
        let mut response = json!({
            "id": id,
            "object": "response",
            "created_at": created_at,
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
        });
        let mut emitter = Emitter::default();
        emitter.push("response.created", json!({"response": response}));
        emitter.push("response.in_progress", json!({"response": response}));

        let mut output = Vec::with_capacity(items.len());
        let mut all_text = String::new();
        let mut has_text = false;
        let mut call_ids = HashSet::new();
        let catalog = Catalog::new(&request.tools)?;
        let allowed_tools: HashSet<&str> = catalog
            .flat
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .collect();
        for (index, item) in items.iter().enumerate() {
            match item {
                OutputItem::Reasoning { deltas, complete } => {
                    if !complete && !incomplete {
                        return Err("unfinished reasoning needs an incomplete response".into());
                    }
                    let item_id = format!("rs_{}_{}", &id[5..], index);
                    let pending = json!({"id":item_id,"type":"reasoning","status":"in_progress","summary":[],"content":[]});
                    emitter.push(
                        "response.output_item.added",
                        json!({"response_id":id,"output_index":index,"item":pending}),
                    );
                    emitter.push("response.content_part.added", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"part":{"type":"reasoning_text","text":""}}));
                    let whole = deltas.concat();
                    for delta in deltas {
                        emitter.push("response.reasoning_text.delta", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"delta":delta}));
                    }
                    emitter.push("response.reasoning_text.done", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"text":whole}));
                    let part = json!({"type":"reasoning_text","text":whole});
                    emitter.push("response.content_part.done", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"part":part}));
                    let done = json!({"id":item_id,"type":"reasoning","status":if *complete {"completed"} else {"incomplete"},"summary":[],"content":[part]});
                    emitter.push(
                        "response.output_item.done",
                        json!({"response_id":id,"output_index":index,"item":done}),
                    );
                    output.push(done);
                }
                OutputItem::Text { deltas } => {
                    has_text = true;
                    let item_id = format!("msg_{}_{}", &id[5..], index);
                    let mut whole = String::new();
                    let pending = json!({"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []});
                    emitter.push(
                        "response.output_item.added",
                        json!({"response_id": id, "output_index": index, "item": pending}),
                    );
                    emitter.push("response.content_part.added", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "part": text_part("")}));
                    for delta in deltas {
                        whole.push_str(delta);
                        emitter.push("response.output_text.delta", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "delta": delta, "logprobs": []}));
                    }
                    all_text.push_str(&whole);
                    emitter.push("response.output_text.done", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "text": whole, "logprobs": []}));
                    emitter.push("response.content_part.done", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "part": text_part(&whole)}));
                    let item_status = if incomplete {
                        "incomplete"
                    } else {
                        "completed"
                    };
                    let done = json!({"id": item_id, "type": "message", "status": item_status, "role": "assistant", "content": [text_part(&whole)]});
                    emitter.push(
                        "response.output_item.done",
                        json!({"response_id": id, "output_index": index, "item": done}),
                    );
                    output.push(done);
                }
                OutputItem::FunctionCall {
                    name,
                    call_id,
                    argument_deltas,
                } => {
                    if name.is_empty() || call_id.is_empty() {
                        return Err("function calls need a name and call_id".to_owned());
                    }
                    if !allowed_tools.contains(name.as_str()) {
                        return Err(format!("function call names an undeclared tool: {name}"));
                    }
                    if !call_ids.insert(call_id) {
                        return Err("function call_id must be unique".to_owned());
                    }
                    let custom = catalog.is_custom(name);
                    let prefix = if custom { "ctc" } else { "fc" };
                    let item_id = format!("{prefix}_{}_{}", &id[5..], index);
                    let arguments = argument_deltas.concat();
                    let parsed_arguments: Value = serde_json::from_str(&arguments)
                        .map_err(|_| "function call arguments must be a JSON object")?;
                    if !parsed_arguments.is_object() {
                        return Err("function call arguments must be a JSON object".to_owned());
                    }
                    if let Some(schema) = catalog
                        .flat
                        .iter()
                        .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name))
                        .and_then(|tool| tool.get("parameters"))
                    {
                        reject_remote_refs(schema)?;
                        let validator = jsonschema::validator_for(schema).map_err(|error| {
                            format!("invalid function parameter schema: {error}")
                        })?;
                        validator.validate(&parsed_arguments).map_err(|error| {
                            format!("function call arguments violate schema: {error}")
                        })?;
                    }
                    let mut done = json!({"id": item_id, "type": "function_call", "status": "completed", "call_id": call_id, "name": name, "arguments": arguments});
                    catalog.restore(&mut done)?;
                    let field = if custom { "input" } else { "arguments" };
                    let (delta_event, done_event) = response_tools::input_events(custom);
                    let mut pending = done.clone();
                    pending["status"] = json!("in_progress");
                    pending[field] = json!("");
                    emitter.push(
                        "response.output_item.added",
                        json!({"response_id":id,"output_index":index,"item":pending}),
                    );
                    let deltas = if custom {
                        vec![done["input"].as_str().expect("restored input").to_owned()]
                    } else {
                        argument_deltas.clone()
                    };
                    for delta in deltas {
                        emitter.push(delta_event, json!({"response_id":id,"item_id":item_id,"output_index":index,"delta":delta}));
                    }
                    emitter.push(done_event, json!({"response_id":id,"item_id":item_id,"output_index":index,field:done[field]}));
                    emitter.push(
                        "response.output_item.done",
                        json!({"response_id": id, "output_index": index, "item": done}),
                    );
                    output.push(done);
                }
            }
        }

        if has_text && !incomplete {
            validate_text_format(request, &all_text)?;
        }
        let total_tokens = usage
            .input_tokens
            .checked_add(usage.output_tokens)
            .ok_or("total token count overflows u64")?;

        response["status"] = json!(if incomplete {
            "incomplete"
        } else {
            "completed"
        });
        if incomplete {
            response["incomplete_details"] = json!({"reason": "max_output_tokens"});
        } else {
            response["completed_at"] = json!(completed_at);
        }
        response["output"] = json!(output);
        response["usage"] = json!({
            "input_tokens": usage.input_tokens,
            "input_tokens_details": {"cached_tokens": usage.cached_tokens},
            "output_tokens": usage.output_tokens,
            "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
            "total_tokens": total_tokens,
        });
        emitter.push(
            if incomplete {
                "response.incomplete"
            } else {
                "response.completed"
            },
            json!({"response": response}),
        );
        Ok(Self {
            response,
            events: emitter.events,
        })
    }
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
        id: &str,
        created_at: u64,
        completed_at: u64,
    ) -> Result<Self, String> {
        Self::build_with_terminal(request, items, usage, id, created_at, completed_at, false)
    }
}

pub fn text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

impl Emitter {
    fn push(&mut self, kind: &'static str, fields: Value) {
        let mut fields = fields
            .as_object()
            .cloned()
            .expect("event fields are an object");
        fields.insert("type".to_owned(), json!(kind));
        fields.insert("sequence_number".to_owned(), json!(self.events.len()));
        self.events.push(Value::Object(fields));
    }
}
