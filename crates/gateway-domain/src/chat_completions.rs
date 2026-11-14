//! Chat Completions requests as Responses requests (STRA-338 S21): the wire types, the translation, and the response
//! fields a chat reply takes from the native Responses object. Pure JSON in, JSON out; the HTTP adapter is
//! `leleka-control-plane`'s `chat`.

use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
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
pub struct StreamOptions {
    include_usage: Option<bool>,
    include_obfuscation: Option<bool>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    role: String,
    content: Option<Value>,
    tool_calls: Option<Vec<Call>>,
    tool_call_id: Option<String>,
    refusal: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: CallFunction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CallFunction {
    name: String,
    arguments: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    #[serde(rename = "type")]
    kind: String,
    function: Function,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Function {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
}

pub type Invalid = (&'static str, &'static str);
/// A message's content: plain text, or (user messages only) the list of text and picture parts in the Responses
/// shape (`input_text` / `input_image`), whose order the template keeps.
pub enum Content {
    Text(String),
    Parts(Vec<Value>),
}

mod content;
mod request;
mod response;

use content::*;

pub use response::{call, finish, identity, usage};

#[cfg(test)]
mod tests;
