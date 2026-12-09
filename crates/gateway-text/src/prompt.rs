//! Chat prompt rendering: the model's real Jinja chat template, executed natively.
//!
//! The pinned Strata template (`third_party/strata/serve/chat_template.jinja`, the Qwen3.8-Flash-Next template with
//! Unsloth's developer-role and tool fixes) is rendered with `minijinja`, configured like the Python server's
//! `ChatTemplate` (`serve/frontend.py`): `trim_blocks` and `lstrip_blocks`, no autoescape, Python-style string
//! methods, a `raise_exception` global, and Python-compatible `tojson` and `trim` filters. All ten cases of
//! `serve/chat_golden.json` render byte for byte.
//!
//! * [`Renderer`] renders any template source with arbitrary JSON messages, tools and keyword arguments
//!   ([`ChatInput`]); [`pinned`] is the compiled default.
//! * [`render`] / [`render_with_tools`] are the typed entry points the Responses path uses.
//!
//! Object key order matters to the model: `tojson` prints keys in the order they were given (the Python server's
//! `tojson` is `json.dumps(..., sort_keys=False)`). [`Json`] keeps that order when it is deserialized directly from
//! request text, whatever features `serde_json` is built with. A `serde_json::Value` keeps it only with the
//! `preserve_order` feature, which this crate declares in its `Cargo.toml` (see `json_order.rs`, whose test fails if it
//! is off); without it the map is sorted and [`Json::from_value`] yields sorted keys. The tool schema heuristic in
//! [`schema_order`] still orders the keys of every schema object that has a `"type"` the conventional way, whatever
//! order the client wrote them in.
use std::{collections::BTreeMap, fmt, sync::OnceLock};

use minijinja::{
    Environment, Error, ErrorKind, State, Value,
    value::{Kwargs, ValueKind},
};
use serde::{
    Deserialize, Serialize, Serializer,
    de::{MapAccess, SeqAccess, Visitor},
    ser::{SerializeMap, SerializeSeq},
};
use serde_json::Value as Plain;

/// The pinned chat template, embedded at build time.
pub const PINNED_TEMPLATE: &str = include_str!("../../../third_party/strata/serve/chat_template.jinja");
pub const QWEN4_TEMPLATE: &str = include_str!("../../../third_party/strata/serve/qwen4/chat_template.jinja");

// ---------------------------------------------------------------------------------------------------------------
// ordered JSON

/// JSON that remembers object key order on its own (`serde_json::Value` sorts keys unless its `preserve_order` feature
/// is on, and a feature is a property of the whole build, not of this type).
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

// ---------------------------------------------------------------------------------------------------------------
// the renderer

/// One rendering: what `ChatTemplate.render(messages, tools, add_generation_prompt, **kwargs)` takes.
#[derive(Debug)]
pub struct ChatInput<'a> {
    pub messages: &'a [Json],
    pub tools: Option<&'a [Json]>,
    pub add_generation_prompt: bool,
    /// Extra template variables (`enable_thinking`, `reasoning_effort`, `preserve_thinking`, ...).
    pub kwargs: Vec<(&'a str, Json)>,
}

pub struct Renderer {
    env: Environment<'static>,
}

// ---------------------------------------------------------------------------------------------------------------
// typed entry points

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
}

/// One item of a message that carries pictures (`serve/frontend.py` `_parts_of`): the template renders a text item
/// as its text and an image item as `<|vision_start|><|image_pad|><|vision_end|>`, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Text(String),
    /// The image's source: a `data:` URL, an http(s) URL or a local path.
    Image(String),
}

#[derive(Clone, Copy, Debug)]
pub struct Message<'a> {
    pub role: Role,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
    /// When set, the message's content for the template is this list (and `content` is not used).
    pub parts: Option<&'a [Part]>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    None,
    Low,
    Medium,
    High,
    #[default]
    XHigh,
}

#[cfg(test)]
#[path = "prompt/tests.rs"]
mod tests;

#[path = "prompt/dialect.rs"]
mod dialect;
pub use dialect::*;
#[path = "prompt/env_settings.rs"]
mod env_settings;
#[path = "prompt/json.rs"]
mod json;
pub use json::*;
#[path = "prompt/python_json.rs"]
mod python_json;
use python_json::*;
#[path = "prompt/qwen4.rs"]
mod qwen4;
pub use qwen4::*;
#[path = "prompt/renderer.rs"]
mod renderer;
pub use renderer::*;
#[path = "prompt/template_render.rs"]
mod template_render;
pub use template_render::*;
