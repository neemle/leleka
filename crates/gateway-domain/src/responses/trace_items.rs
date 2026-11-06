//! The per-item part of the response trace: the events of one output item and the finished item.

use crate::responses::output::OutputItem;
use crate::responses::request::CreateRequest;
use crate::responses::schema::reject_remote_refs;
use crate::responses::trace::{Emitter, Stamp, text_part};
use crate::responses::validate::validate_text_format;
use leleka_gateway_text::response_tools::{self, Catalog};
use serde_json::{Value, json};
use std::collections::HashSet;

/// What the output items accumulate while their events are written.
pub(super) struct ItemWriter<'a> {
    id: &'a str,
    incomplete: bool,
    catalog: Catalog,
    call_ids: HashSet<String>,
    emitter: Emitter,
    output: Vec<Value>,
    all_text: String,
    has_text: bool,
}

impl<'a> ItemWriter<'a> {
    pub(super) fn new(
        tools: &[Value],
        stamp: Stamp<'a>,
        emitter: Emitter,
        capacity: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            id: stamp.id,
            incomplete: stamp.incomplete,
            catalog: Catalog::new(tools)?,
            call_ids: HashSet::new(),
            emitter,
            output: Vec::with_capacity(capacity),
            all_text: String::new(),
            has_text: false,
        })
    }

    /// The events and the finished items.
    pub(super) fn into_parts(self) -> (Emitter, Vec<Value>) {
        (self.emitter, self.output)
    }

    pub(super) fn write(&mut self, index: usize, item: &OutputItem) -> Result<(), String> {
        match item {
            OutputItem::Reasoning { deltas, complete } => self.reasoning(index, deltas, *complete),
            OutputItem::Text { deltas } => {
                self.text(index, deltas);
                Ok(())
            }
            OutputItem::FunctionCall {
                name,
                call_id,
                argument_deltas,
            } => self.function_call(index, name, call_id, argument_deltas),
        }
    }

    /// The text of the items must satisfy `text.format`, unless the response is cut short.
    pub(super) fn check_text_format(&self, request: &CreateRequest) -> Result<(), String> {
        if self.has_text && !self.incomplete {
            validate_text_format(request, &self.all_text)?;
        }
        Ok(())
    }

    fn item_added(&mut self, index: usize, item: Value) {
        let id = self.id;
        let fields = json!({"response_id": id, "output_index": index, "item": item});
        self.emitter.push("response.output_item.added", fields);
    }

    fn item_done(&mut self, index: usize, item: Value) {
        let id = self.id;
        let fields = json!({"response_id": id, "output_index": index, "item": item.clone()});
        self.emitter.push("response.output_item.done", fields);
        self.output.push(item);
    }

    /// An event of a content part: the ids, `content_index` 0 and then the given fields in order.
    fn part_event(
        &mut self,
        kind: &'static str,
        item_id: &str,
        index: usize,
        tail: Vec<(&str, Value)>,
    ) {
        let id = self.id;
        let mut fields = json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0});
        let object = fields.as_object_mut().expect("event fields are an object");
        for (key, value) in tail {
            object.insert(key.to_owned(), value);
        }
        self.emitter.push(kind, fields);
    }

    fn reasoning(&mut self, index: usize, deltas: &[String], complete: bool) -> Result<(), String> {
        if !complete && !self.incomplete {
            return Err("unfinished reasoning needs an incomplete response".into());
        }
        let item_id = format!("rs_{}_{}", &self.id[5..], index);
        let pending = json!({"id":item_id,"type":"reasoning","status":"in_progress","summary":[],"content":[]});
        self.item_added(index, pending);
        let empty = json!({"type":"reasoning_text","text":""});
        self.part_event(
            "response.content_part.added",
            &item_id,
            index,
            vec![("part", empty)],
        );
        let whole = deltas.concat();
        for delta in deltas {
            let tail = vec![("delta", json!(delta))];
            self.part_event("response.reasoning_text.delta", &item_id, index, tail);
        }
        self.part_event(
            "response.reasoning_text.done",
            &item_id,
            index,
            vec![("text", json!(whole))],
        );
        let part = json!({"type":"reasoning_text","text":whole});
        self.part_event(
            "response.content_part.done",
            &item_id,
            index,
            vec![("part", part.clone())],
        );
        let status = if complete { "completed" } else { "incomplete" };
        let done =
            json!({"id":item_id,"type":"reasoning","status":status,"summary":[],"content":[part]});
        self.item_done(index, done);
        Ok(())
    }

    fn text(&mut self, index: usize, deltas: &[String]) {
        self.has_text = true;
        let item_id = format!("msg_{}_{}", &self.id[5..], index);
        let pending = json!({
            "id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []
        });
        self.item_added(index, pending);
        self.part_event(
            "response.content_part.added",
            &item_id,
            index,
            vec![("part", text_part(""))],
        );
        let mut whole = String::new();
        for delta in deltas {
            whole.push_str(delta);
            let tail = vec![("delta", json!(delta)), ("logprobs", json!([]))];
            self.part_event("response.output_text.delta", &item_id, index, tail);
        }
        self.all_text.push_str(&whole);
        let tail = vec![("text", json!(whole)), ("logprobs", json!([]))];
        self.part_event("response.output_text.done", &item_id, index, tail);
        self.part_event(
            "response.content_part.done",
            &item_id,
            index,
            vec![("part", text_part(&whole))],
        );
        let status = if self.incomplete {
            "incomplete"
        } else {
            "completed"
        };
        let done = json!({
            "id": item_id, "type": "message", "status": status, "role": "assistant",
            "content": [text_part(&whole)]
        });
        self.item_done(index, done);
    }

    fn declared_tool(&self, name: &str) -> Option<&Value> {
        self.catalog
            .flat
            .iter()
            .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name))
    }

    fn check_call(&mut self, name: &str, call_id: &str) -> Result<(), String> {
        if name.is_empty() || call_id.is_empty() {
            return Err("function calls need a name and call_id".to_owned());
        }
        if self.declared_tool(name).is_none() {
            return Err(format!("function call names an undeclared tool: {name}"));
        }
        if !self.call_ids.insert(call_id.to_owned()) {
            return Err("function call_id must be unique".to_owned());
        }
        Ok(())
    }

    /// The arguments must be a JSON object that satisfies the declared parameter schema.
    fn check_arguments(&self, name: &str, arguments: &str) -> Result<(), String> {
        let parsed_arguments: Value = serde_json::from_str(arguments)
            .map_err(|_| "function call arguments must be a JSON object")?;
        if !parsed_arguments.is_object() {
            return Err("function call arguments must be a JSON object".to_owned());
        }
        if let Some(schema) = self
            .declared_tool(name)
            .and_then(|tool| tool.get("parameters"))
        {
            reject_remote_refs(schema)?;
            let validator = jsonschema::validator_for(schema)
                .map_err(|error| format!("invalid function parameter schema: {error}"))?;
            validator
                .validate(&parsed_arguments)
                .map_err(|error| format!("function call arguments violate schema: {error}"))?;
        }
        Ok(())
    }

    fn function_call(
        &mut self,
        index: usize,
        name: &str,
        call_id: &str,
        argument_deltas: &[String],
    ) -> Result<(), String> {
        self.check_call(name, call_id)?;
        let custom = self.catalog.is_custom(name);
        let prefix = if custom { "ctc" } else { "fc" };
        let item_id = format!("{prefix}_{}_{}", &self.id[5..], index);
        let arguments = argument_deltas.concat();
        self.check_arguments(name, &arguments)?;
        let mut done = json!({
            "id": item_id, "type": "function_call", "status": "completed", "call_id": call_id, "name": name,
            "arguments": arguments
        });
        self.catalog.restore(&mut done)?;
        let field = if custom { "input" } else { "arguments" };
        let mut pending = done.clone();
        pending["status"] = json!("in_progress");
        pending[field] = json!("");
        self.item_added(index, pending);
        let deltas = if custom {
            vec![done["input"].as_str().expect("restored input").to_owned()]
        } else {
            argument_deltas.to_vec()
        };
        self.call_input_events(index, &item_id, custom, deltas, &done[field]);
        self.item_done(index, done);
        Ok(())
    }

    fn call_input_events(
        &mut self,
        index: usize,
        item_id: &str,
        custom: bool,
        deltas: Vec<String>,
        input: &Value,
    ) {
        let id = self.id;
        let (delta_event, done_event) = response_tools::input_events(custom);
        let field = if custom { "input" } else { "arguments" };
        for delta in deltas {
            let fields =
                json!({"response_id":id,"item_id":item_id,"output_index":index,"delta":delta});
            self.emitter.push(delta_event, fields);
        }
        let fields = json!({"response_id":id,"item_id":item_id,"output_index":index,field:input});
        self.emitter.push(done_event, fields);
    }
}
