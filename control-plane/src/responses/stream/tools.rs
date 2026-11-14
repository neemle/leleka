//! Streaming of tool calls (moved from responses.rs, STRA-338 S6).

use super::{
    Catalog, CreateRequest, OutputItem, ResponseIdentity, ResponseTrace, Value, json, mpsc, send_stream_event,
    text_part, zero_usage,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role};
use leleka_gateway_domain::output::OutputEvent;

pub(super) struct ToolStream {
    pub(super) sender: mpsc::Sender<Value>,
    pub(super) sequence: usize,
    pub(super) response_id: String,
    pub(super) items: Vec<OutputItem>,
}

impl ToolStream {
    pub(super) async fn event(&mut self, kind: &'static str, fields: Value) -> Result<(), String> {
        if send_stream_event(&self.sender, &mut self.sequence, kind, fields).await {
            Ok(())
        } else {
            Err("stream client disconnected".into())
        }
    }

    /// Announce a new assistant message item (and its empty text part) and start collecting its deltas.
    async fn open_text_item(&mut self) -> Result<(), String> {
        let index = self.items.len();
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        self.event(
            "response.output_item.added",
            json!({"response_id":self.response_id,"output_index":index,"item":{
                "id":item_id,"type":"message","status":"in_progress","role":"assistant","content":[]}}),
        )
        .await?;
        self.event(
            "response.content_part.added",
            json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                "content_index":0,"part":text_part("")}),
        )
        .await?;
        self.items.push(OutputItem::Text { deltas: Vec::new() });
        Ok(())
    }

    pub(super) async fn text(&mut self, delta: String) -> Result<(), String> {
        if !matches!(self.items.last(), Some(OutputItem::Text { .. })) {
            self.open_text_item().await?;
        }
        let index = self.items.len() - 1;
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        if !delta.is_empty() {
            self.event(
                "response.output_text.delta",
                json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                    "content_index":0,"delta":delta,"logprobs":[]}),
            )
            .await?;
            if let Some(OutputItem::Text { deltas }) = self.items.last_mut() {
                deltas.push(delta);
            }
        }
        Ok(())
    }

    pub(super) async fn finish_text(&mut self, incomplete: bool) -> Result<(), String> {
        let Some(OutputItem::Text { deltas }) = self.items.last() else {
            return Ok(());
        };
        let text = deltas.concat();
        let index = self.items.len() - 1;
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        self.event(
            "response.output_text.done",
            json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                "content_index":0,"text":text,"logprobs":[]}),
        )
        .await?;
        self.event(
            "response.content_part.done",
            json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,
                "content_index":0,"part":text_part(&text)}),
        )
        .await?;
        let status = if incomplete {
            "incomplete"
        } else {
            "completed"
        };
        let item = json!({
            "id":item_id,"type":"message","status":status,"role":"assistant","content":[text_part(&text)],
        });
        let fields = json!({"response_id":self.response_id,"output_index":index,"item":item});
        self.event("response.output_item.done", fields).await
    }

    pub(super) async fn event_item(
        &mut self,
        request: &CreateRequest,
        event: OutputEvent,
        created_at: u64,
    ) -> Result<(), String> {
        match event {
            OutputEvent::Text(text) => self.text(text).await,
            OutputEvent::Call { name, arguments } => {
                self.call(request, name, arguments.to_string(), created_at)
                    .await
            }
            OutputEvent::ReasoningDelta(_) | OutputEvent::Reasoned { .. } => Ok(()),
        }
    }

    fn call_count(&self) -> usize {
        self.items
            .iter()
            .filter(|item| matches!(item, OutputItem::FunctionCall { .. }))
            .count()
    }

    /// Publish a complete, validated call: its item events, then record it in the answer.
    async fn call(
        &mut self,
        request: &CreateRequest,
        name: String,
        arguments: String,
        created_at: u64,
    ) -> Result<(), String> {
        request.validate_tool_count(self.call_count() + 1)?;
        let call_id = format!("call_{}_{}", &self.response_id[5..], self.items.len());
        let parts = CallText {
            name: &name,
            call_id: &call_id,
            arguments: &arguments,
        };
        self.validate_call(request, parts, created_at)?;
        self.finish_text(false).await?;
        self.emit_call(request, &name, &call_id, &arguments).await?;
        self.items.push(OutputItem::FunctionCall {
            name,
            call_id,
            argument_deltas: vec![arguments],
        });
        Ok(())
    }

    /// Validate the complete arguments before exposing a callable item to clients.
    fn validate_call(
        &self,
        request: &CreateRequest,
        parts: CallText<'_>,
        created_at: u64,
    ) -> Result<(), String> {
        let item = OutputItem::FunctionCall {
            name: parts.name.to_owned(),
            call_id: parts.call_id.to_owned(),
            argument_deltas: vec![parts.arguments.to_owned()],
        };
        let identity = ResponseIdentity::new(&self.response_id, created_at, created_at);
        ResponseTrace::build(request, &[item], zero_usage(), identity)?;
        Ok(())
    }

    /// The item events of a call: added (arguments still empty), the argument or input delta and done, item done.
    async fn emit_call(
        &mut self,
        request: &CreateRequest,
        name: &str,
        call_id: &str,
        arguments: &str,
    ) -> Result<(), String> {
        let index = self.items.len();
        let catalog = Catalog::new(&request.tools)?;
        let custom = catalog.is_custom(name);
        let prefix = if custom { "ctc" } else { "fc" };
        let item_id = format!("{prefix}_{}_{}", &self.response_id[5..], index);
        let call = CallJson {
            item_id: &item_id,
            call_id,
            name,
        };
        let completed = call.restored(&catalog, "completed", arguments)?;
        let pending = call.restored(&catalog, "in_progress", "")?;
        let events = CallEvents {
            index,
            item_id: &item_id,
            custom,
            pending,
            completed,
        };
        self.emit_call_events(events).await
    }

    async fn emit_call_events(&mut self, call: CallEvents<'_>) -> Result<(), String> {
        let CallEvents {
            index,
            item_id,
            custom,
            pending,
            completed,
        } = call;
        self.event(
            "response.output_item.added",
            json!({"response_id":self.response_id,"output_index":index,"item":pending}),
        )
        .await?;
        let field = if custom { "input" } else { "arguments" };
        let (delta_event, done_event) = crate::response_tools::input_events(custom);
        let delta = json!({
            "response_id":self.response_id,"item_id":item_id,"output_index":index,"delta":completed[field],
        });
        self.event(delta_event, delta).await?;
        let done = json!({
            "response_id":self.response_id,"item_id":item_id,"output_index":index,field:completed[field],
        });
        self.event(done_event, done).await?;
        let item = json!({"response_id":self.response_id,"output_index":index,"item":completed});
        self.event("response.output_item.done", item).await
    }
}

/// The name, id and complete arguments of a call.
#[derive(Clone, Copy)]
struct CallText<'a> {
    name: &'a str,
    call_id: &'a str,
    arguments: &'a str,
}

/// What the events of a call publish: where it sits, its id, whether it is a custom tool and its two forms.
struct CallEvents<'a> {
    index: usize,
    item_id: &'a str,
    custom: bool,
    pending: Value,
    completed: Value,
}

/// The function-call item of a response as the client declared it.
struct CallJson<'a> {
    item_id: &'a str,
    call_id: &'a str,
    name: &'a str,
}

impl CallJson<'_> {
    /// The item with the given status and arguments, in the catalog's own form (custom tools read `input`).
    fn restored(&self, catalog: &Catalog, status: &str, arguments: &str) -> Result<Value, String> {
        let mut item = json!({
            "id":self.item_id,"type":"function_call","status":status,
            "call_id":self.call_id,"name":self.name,"arguments":arguments,
        });
        catalog.restore(&mut item)?;
        Ok(item)
    }
}
