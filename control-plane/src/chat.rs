//! Stateless, one-choice Chat Completions adapter over native Responses.
use crate::{app::AppState, responses};
use axum::{
    Json,
    body::{Body, to_bytes},
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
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

use crate::native_events::{MAX_EVENT, NativeEvents};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    n: Option<u32>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    #[serde(default)]
    tools: Vec<Tool>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<Value>,
    reasoning_effort: Option<String>,
    store: Option<bool>,
    stop: Option<Value>,
    logprobs: Option<bool>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: Option<bool>,
    include_obfuscation: Option<bool>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Option<Value>,
    tool_calls: Option<Vec<Call>>,
    tool_call_id: Option<String>,
    refusal: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: CallFunction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallFunction {
    name: String,
    arguments: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tool {
    #[serde(rename = "type")]
    kind: String,
    function: Function,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Function {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
}

type Invalid = (&'static str, &'static str);
/// A message's content: plain text, or (user messages only) the list of text and picture parts in the Responses
/// shape (`input_text` / `input_image`), whose order the template keeps.
enum Content {
    Text(String),
    Parts(Vec<Value>),
}

struct Events(mpsc::Receiver<Event>);

mod invalid;
#[allow(unused_imports)]
pub use invalid::*;
mod impl_request;
#[allow(unused_imports)]
pub use impl_request::*;
mod completion;
#[allow(unused_imports)]
pub use completion::*;
mod stream_response;
#[allow(unused_imports)]
pub use stream_response::*;
