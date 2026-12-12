//! The streaming reply of the Anthropic Messages endpoint: converts the native Responses event stream into Messages
//! events (`message_start`, content blocks for text and tool use, `message_delta`, `message_stop`, or an error
//! event) and serves it as server-sent events. `Blocks` tracks which content block is open.

use super::{
    Body, Event, Events, IntoResponse, NativeEvents, Response, Sse, StatusCode, Value, close_text, error_value, json,
    message, mpsc, send, stop, tool, usage,
};
use std::ops::ControlFlow;

type Step = Result<ControlFlow<()>, &'static str>;
const NEXT: Step = Ok(ControlFlow::Continue(()));
const END: Step = Ok(ControlFlow::Break(()));

/// The content blocks sent so far: the index of the next one and whether a text block is open.
struct Blocks<'a> {
    sender: &'a mpsc::Sender<Event>,
    index: usize,
    active: bool,
    in_progress_seen: bool,
}

impl Blocks<'_> {
    async fn event(&mut self, e: &Value) -> Step {
        match e["type"].as_str() {
            Some("response.created") => self.message_start(e).await,
            Some("response.in_progress") => self.still_in_progress().await,
            Some("response.output_text.delta") => self.text_delta(e).await,
            Some("response.output_text.done") => self.text_done(e).await,
            Some("response.output_item.done") if e["item"]["type"] == "function_call" => self.tool_call(e).await,
            Some("response.completed" | "response.incomplete") => self.finish(e).await,
            Some("response.failed") => self.fail(e).await,
            _ => NEXT,
        }
    }

    async fn message_start(&mut self, e: &Value) -> Step {
        let start = json!({"type":"message_start","message":message(&e["response"],true)?});
        send(self.sender, start).await?;
        NEXT
    }

    /// The native stream says `response.in_progress` again while it is silent: the protocol's `ping`. The first one
    /// only opens the stream.
    async fn still_in_progress(&mut self) -> Step {
        if std::mem::replace(&mut self.in_progress_seen, true) {
            send(self.sender, json!({"type":"ping"})).await?;
        }
        NEXT
    }

    async fn open_text(&mut self) -> Result<(), &'static str> {
        let block = json!({"type":"content_block_start","index":self.index,"content_block":{"type":"text","text":""}});
        send(self.sender, block).await?;
        self.active = true;
        Ok(())
    }

    async fn text_delta(&mut self, e: &Value) -> Step {
        if !self.active {
            self.open_text().await?;
        }
        let text = json!({"type":"text_delta","text":e["delta"]});
        let delta = json!({"type":"content_block_delta","index":self.index,"delta":text});
        send(self.sender, delta).await?;
        NEXT
    }

    async fn text_done(&mut self, e: &Value) -> Step {
        if !self.active && e["text"] == "" {
            self.open_text().await?;
        }
        close_text(self.sender, &mut self.active, &mut self.index).await?;
        NEXT
    }

    async fn tool_call(&mut self, e: &Value) -> Step {
        close_text(self.sender, &mut self.active, &mut self.index).await?;
        let mut block = tool(&e["item"])?;
        block["input"] = json!({});
        let index = self.index;
        send(self.sender, json!({"type":"content_block_start","index":index,"content_block":block})).await?;
        let arguments = &e["item"]["arguments"];
        let json_delta = json!({"type":"input_json_delta","partial_json":arguments});
        let delta = json!({"type":"content_block_delta","index":index,"delta":json_delta});
        send(self.sender, delta).await?;
        send(self.sender, json!({"type":"content_block_stop","index":index})).await?;
        self.index += 1;
        NEXT
    }

    async fn finish(&mut self, e: &Value) -> Step {
        close_text(self.sender, &mut self.active, &mut self.index).await?;
        let ended = json!({"stop_reason":stop(&e["response"]),"stop_sequence":null});
        let delta = json!({"type":"message_delta","delta":ended,"usage":usage(&e["response"])});
        send(self.sender, delta).await?;
        send(self.sender, json!({"type":"message_stop"})).await?;
        END
    }

    async fn fail(&mut self, e: &Value) -> Step {
        let reason = e["response"]["error"]["message"].as_str().unwrap_or("Generation failed");
        send(self.sender, error_value(StatusCode::BAD_GATEWAY, reason)).await?;
        END
    }
}

pub(super) async fn adapt(body: &mut Body, sender: &mpsc::Sender<Event>) -> Result<(), &'static str> {
    let mut reader = NativeEvents::new(body);
    let mut blocks = Blocks { sender, index: 0, active: false, in_progress_seen: false };
    loop {
        let e = tokio::select! {_=sender.closed()=>return Ok(()),e=reader.next()=>e?};
        if blocks.event(&e).await?.is_break() {
            return Ok(());
        }
    }
}
pub(super) fn stream_response(mut body: Body) -> Response {
    let (sender, receiver) = mpsc::channel(8);
    tokio::spawn(async move {
        let result = adapt(&mut body, &sender).await;
        drop(body);
        if let Err(message) = result {
            let _ = send(&sender, error_value(StatusCode::BAD_GATEWAY, message)).await;
        }
    });
    Sse::new(Events(receiver)).keep_alive(crate::native_events::keep_alive()).into_response()
}
