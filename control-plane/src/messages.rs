//! Stateless Anthropic Messages text/client-tool adapter. No remote model service.
use crate::{
    app::AppState,
    native_events::{MAX_EVENT, NativeEvents},
    responses,
};
use axum::{
    Json,
    body::{Body, to_bytes},
    extract::{Request as HttpRequest, State, rejection::JsonRejection},
    http::{StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response, Sse, sse::Event},
};
use futures_core::Stream;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::mpsc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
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
struct CountRequest {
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
enum Block {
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
struct Events(mpsc::Receiver<Event>);

#[cfg(test)]
mod tests;

mod impl_countrequest;
#[allow(unused_imports)]
pub use impl_countrequest::*;
mod error_type;
#[allow(unused_imports)]
pub use error_type::*;
mod adapt;
#[allow(unused_imports)]
pub use adapt::*;
