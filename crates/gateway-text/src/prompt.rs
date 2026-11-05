//! Chat prompt rendering: the model's real Jinja chat template, executed natively.
//!
//! The pinned Strata template (`engine/strata/serve/chat_template.jinja`, the Qwen3.8-Flash-Next template with
//! Unsloth's developer-role and tool fixes) is rendered with `minijinja`, configured like the Python server's
//! `ChatTemplate` (`serve/frontend.py`): `trim_blocks` and `lstrip_blocks`, no autoescape, Python-style string
//! methods, a `raise_exception` global, and Python-compatible `tojson` and `trim` filters. All ten cases of
//! `serve/chat_golden.json` render byte for byte; `scripts/offline/diff_chat_template.py` compares the two renderers
//! over generated conversations.
//!
//! * [`Renderer`] renders any template source with arbitrary JSON messages, tools and keyword arguments
//!   ([`ChatInput`]); [`pinned`] is the compiled default.
//! * [`render`] / [`render_with_tools`] are the typed entry points the Responses path uses.
//!
//! Object key order matters to the model: `tojson` prints keys in the order they were given (the Python server's `tojson`
//! is `json.dumps(..., sort_keys=False)`). [`Json`] keeps that order when it is deserialized directly from request text,
//! whatever features `serde_json` is built with. A `serde_json::Value` keeps it only with the `preserve_order` feature,
//! which this crate declares in its `Cargo.toml` (see `json_order.rs`, whose test fails if it is off); without it the map
//! is sorted and [`Json::from_value`] yields sorted keys. The tool schema heuristic in [`schema_order`] still orders the
//! keys of every schema object that has a `"type"` the conventional way, whatever order the client wrote them in.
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
pub const PINNED_TEMPLATE: &str = include_str!("../../../engine/strata/serve/chat_template.jinja");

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

impl Json {
    pub fn object<const N: usize>(fields: [(&str, Json); N]) -> Self {
        Self::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    pub fn str(value: &str) -> Self {
        Self::String(value.to_owned())
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// From a `serde_json::Value`: keys come out in the order the value holds them (insertion order with `preserve_order`,
    /// which this crate declares; sorted otherwise).
    pub fn from_value(value: &Plain) -> Self {
        match value {
            Plain::Null => Self::Null,
            Plain::Bool(b) => Self::Bool(*b),
            Plain::Number(n) => Self::Number(n.clone()),
            Plain::String(s) => Self::String(s.clone()),
            Plain::Array(items) => Self::Array(items.iter().map(Self::from_value).collect()),
            Plain::Object(fields) => Self::Object(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), Self::from_value(v)))
                    .collect(),
            ),
        }
    }

    /// Like [`Json::from_value`], but every object that has a `"type"` key is ordered the way JSON Schema is
    /// conventionally written (see [`schema_order`]). It was written for a `serde_json::Value` that had sorted the client's
    /// keys away; the value now keeps them, so this only differs from the client's order for a schema object that was not
    /// written in that convention (none of the 281 schemas in the repository's fixtures: Codex, Claude Code and the tool
    /// corpus). Objects without a `"type"` (`properties`, `definitions`) keep the client's order.
    pub fn from_schema_value(value: &Plain) -> Self {
        match value {
            Plain::Array(items) => Self::Array(items.iter().map(Self::from_schema_value).collect()),
            Plain::Object(fields) => {
                let mut keys: Vec<&String> = fields.keys().collect();
                if fields.contains_key("type") {
                    keys.sort_by_key(|key| (schema_order(key), key.as_str()));
                }
                Self::Object(
                    keys.into_iter()
                        .map(|k| (k.clone(), Self::from_schema_value(&fields[k])))
                        .collect(),
                )
            }
            other => Self::from_value(other),
        }
    }
}

/// Position of a JSON Schema keyword in the conventional writing order.
pub fn schema_order(key: &str) -> u8 {
    match key {
        "type" => 0,
        "properties" => 1,
        "required" => 2,
        "items" => 3,
        "enum" => 4,
        "description" => 5,
        "additionalProperties" => 6,
        _ => 7,
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_unit(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            Self::Number(n) => n.serialize(serializer),
            Self::String(s) => serializer.serialize_str(s),
            Self::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Object(fields) => {
                let mut map = serializer.serialize_map(Some(fields.len()))?;
                for (k, v) in fields {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }

            fn visit_none<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }

            fn visit_some<D: serde::Deserializer<'de>>(self, d: D) -> Result<Json, D::Error> {
                Json::deserialize(d)
            }

            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Json, E> {
                serde_json::Number::from_f64(v)
                    .map(Json::Number)
                    .ok_or_else(|| E::custom("non-finite number"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::String(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Json, E> {
                Ok(Json::String(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Json::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut fields: Vec<(String, Json)> = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, Json>()? {
                    // a repeated key keeps its first position and takes the last value, as a Python dict does
                    match fields.iter_mut().find(|(k, _)| *k == key) {
                        Some(slot) => slot.1 = value,
                        None => fields.push((key, value)),
                    }
                }
                Ok(Json::Object(fields))
            }
        }
        deserializer.deserialize_any(V)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Python-compatible filters

/// `str.isspace()` for one character: Unicode White_Space plus the four separator controls U+001C-U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Jinja's `trim` filter is `str.strip(chars)`.
fn trim(value: Value, chars: Option<String>) -> String {
    let text = if value.is_undefined() {
        String::new()
    } else {
        value.to_string()
    };
    match chars {
        None => text.trim_matches(py_space).to_owned(),
        Some(set) => text.trim_matches(|c| set.contains(c)).to_owned(),
    }
}

/// Python's `repr(float)` as `json.dumps` writes it: shortest round-trip digits, exponent form outside 1e-4..1e16.
fn python_float(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }
    let scientific = format!("{value:e}"); // shortest digits: "-1.2345e-5"
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent digits");
    let (sign, digits) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = digits.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let point = exponent as usize + 1;
            if digits.len() <= point {
                format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
            } else {
                format!("{sign}{}.{}", &digits[..point], &digits[point..])
            }
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        }
    } else {
        let mut out = format!("{sign}{}", &digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        format!(
            "{out}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    }
}

fn json_string(text: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && !c.is_ascii() => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(
    value: &Value,
    sort_keys: bool,
    ensure_ascii: bool,
    out: &mut String,
) -> Result<(), Error> {
    match value.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if value.is_integer() {
                out.push_str(&value.to_string());
            } else {
                let float = f64::try_from(value.clone())?;
                if !float.is_finite() {
                    out.push_str(if float.is_nan() {
                        "NaN"
                    } else if float > 0.0 {
                        "Infinity"
                    } else {
                        "-Infinity"
                    });
                } else {
                    out.push_str(&python_float(float));
                }
            }
        }
        ValueKind::String => json_string(value.as_str().unwrap_or_default(), ensure_ascii, out),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (at, item) in value.try_iter()?.enumerate() {
                if at > 0 {
                    out.push_str(", ");
                }
                write_json(&item, sort_keys, ensure_ascii, out)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = value.try_iter()?.collect();
            if sort_keys {
                keys.sort_by_key(|k| k.to_string());
            }
            out.push('{');
            for (at, key) in keys.iter().enumerate() {
                if at > 0 {
                    out.push_str(", ");
                }
                let Some(name) = key.as_str() else {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson keys must be strings",
                    ));
                };
                json_string(name, ensure_ascii, out);
                out.push_str(": ");
                write_json(&value.get_item(key)?, sort_keys, ensure_ascii, out)?;
            }
            out.push('}');
        }
        other => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("Object of type {other:?} is not JSON serializable"),
            ));
        }
    }
    Ok(())
}

/// The server's `tojson`: `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
fn tojson(_state: &State, value: Value, kwargs: Kwargs) -> Result<String, Error> {
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let indent: Option<Value> = kwargs.get("indent")?;
    let separators: Option<Value> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    if indent.is_some_and(|v| !v.is_none()) || separators.is_some_and(|v| !v.is_none()) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson with indent or separators is not supported by the native renderer",
        ));
    }
    let mut out = String::new();
    write_json(&value, sort_keys, ensure_ascii, &mut out)?;
    Ok(out)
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

/// `STRATA_KEEP_EMPTY_TURNS=1` renders completed empty assistant turns as before (`ChatTemplate.render`).
fn keep_empty_turns() -> bool {
    std::env::var_os("STRATA_KEEP_EMPTY_TURNS").is_some_and(|v| v == "1")
}

/// `serve/frontend.py` `_text_of`, as far as the emptiness test needs it: the text of a message's content, or the `TypeError`
/// Python raises for a content it cannot iterate (a number or a boolean). A string is itself, a list joins the `text` of its text
/// parts (type `text`, `input_text` or no type), an object is iterated by key (no part is a dict, so its text is empty).
fn content_text(content: Option<&Json>) -> Result<String, String> {
    match content {
        None | Some(Json::Null) | Some(Json::Object(_)) => Ok(String::new()),
        Some(Json::String(text)) => Ok(text.clone()),
        Some(Json::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let Json::Object(_) = part else { continue };
                let text_part = match part.get("type") {
                    None | Some(Json::Null) => true,
                    Some(Json::String(kind)) => kind == "text" || kind == "input_text",
                    Some(_) => false,
                };
                if !text_part {
                    continue;
                }
                match part.get("text") {
                    None => {}
                    Some(Json::String(piece)) => text.push_str(piece),
                    Some(_) => {
                        return Err("TypeError: sequence item: expected str instance".into());
                    }
                }
            }
            Ok(text)
        }
        Some(_) => Err("TypeError: object is not iterable".into()),
    }
}

/// `serve/frontend.py` `_has_image`: a list content with an `image_url`, `input_image` or `image` part.
fn content_has_image(content: Option<&Json>) -> bool {
    let Some(Json::Array(parts)) = content else {
        return false;
    };
    parts.iter().any(|part| {
        matches!(part.get("type"), Some(Json::String(t)) if matches!(t.as_str(), "image_url" | "input_image" | "image"))
    })
}

/// Python truthiness of a JSON value (`not m.get("tool_calls")`).
fn truthy(value: Option<&Json>) -> bool {
    match value {
        None | Some(Json::Null) | Some(Json::Bool(false)) => false,
        Some(Json::Bool(true)) => true,
        Some(Json::Number(n)) => n.as_f64().is_none_or(|f| f != 0.0),
        Some(Json::String(s)) => !s.is_empty(),
        Some(Json::Array(items)) => !items.is_empty(),
        Some(Json::Object(fields)) => !fields.is_empty(),
    }
}

/// A completed empty assistant turn: an assistant message with no text (after `str.strip`), no picture and no tool calls.
/// A reasoning content does not keep it.
fn is_empty_assistant_turn(message: &Json) -> Result<bool, String> {
    if !matches!(message.get("role"), Some(Json::String(role)) if role == "assistant") {
        return Ok(false);
    }
    let content = message.get("content");
    Ok(content_text(content)?.trim_matches(py_space).is_empty()
        && !content_has_image(content)
        && !truthy(message.get("tool_calls")))
}

/// `ChatTemplate.render` (serve/frontend.py, Strata 0.1.50, #843): "Do not use completed empty assistant turns as examples
/// for the next reply. Keep the final message." The template sees the list without them; `STRATA_KEEP_EMPTY_TURNS=1` keeps them.
fn without_empty_assistant_turns(messages: &[Json]) -> Result<Vec<Json>, String> {
    let mut kept = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        if index + 1 == messages.len() || keep_empty_turns() || !is_empty_assistant_turn(message)? {
            kept.push(message.clone());
        }
    }
    Ok(kept)
}

pub struct Renderer {
    env: Environment<'static>,
}

impl Renderer {
    /// A template configured like `ChatTemplate`: `trim_blocks`, `lstrip_blocks`, no autoescape, Python string
    /// methods, `raise_exception`, `tojson`, `trim`.
    pub fn new(source: &str) -> Result<Self, String> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_keep_trailing_newline(false);
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_filter("trim", trim);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_template_owned("chat", source.to_owned())
            .map_err(|e| format!("chat template does not compile: {e:#}"))?;
        Ok(Self { env })
    }

    pub fn render(&self, input: &ChatInput<'_>) -> Result<String, String> {
        let mut context: BTreeMap<&str, Value> = BTreeMap::new();
        let messages = without_empty_assistant_turns(input.messages)?;
        context.insert("messages", Value::from_serialize(&messages));
        context.insert(
            "tools",
            input.tools.map_or(Value::from(()), Value::from_serialize),
        );
        context.insert(
            "add_generation_prompt",
            Value::from(input.add_generation_prompt),
        );
        for (name, value) in &input.kwargs {
            context.insert(name, Value::from_serialize(value));
        }
        self.env
            .get_template("chat")
            .and_then(|template| template.render(&context))
            .map_err(|error| {
                error
                    .detail()
                    .map_or_else(|| error.to_string(), str::to_owned)
            })
    }
}

/// The compiled pinned template.
pub fn pinned() -> &'static Renderer {
    static PINNED: OnceLock<Renderer> = OnceLock::new();
    PINNED
        .get_or_init(|| Renderer::new(PINNED_TEMPLATE).expect("the pinned chat template compiles"))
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

impl Role {
    fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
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

impl<'a> Message<'a> {
    /// A completed empty assistant turn (see [`without_empty_assistant_turns`]): no text after `str.strip`, no picture, and (the
    /// typed messages carry none) no tool calls.
    fn is_empty_assistant_turn(&self) -> bool {
        if self.role != Role::Assistant {
            return false;
        }
        match self.parts {
            None => self.content.trim_matches(py_space).is_empty(),
            Some(parts) => parts.iter().all(|part| match part {
                Part::Text(text) => text.trim_matches(py_space).is_empty(),
                Part::Image(_) => false,
            }),
        }
    }

    pub fn text(role: Role, content: &'a str, reasoning: Option<&'a str>) -> Self {
        Self {
            role,
            content,
            reasoning,
            parts: None,
        }
    }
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

impl Effort {
    /// `serve/frontend.py::effort_kwargs`: the template's `enable_thinking` / `reasoning_effort`.
    pub fn kwargs(self) -> Vec<(&'static str, Json)> {
        match self {
            Self::None => vec![("enable_thinking", Json::Bool(false))],
            Self::Low => vec![("reasoning_effort", Json::str("low"))],
            Self::Medium => vec![("reasoning_effort", Json::str("medium"))],
            Self::High => vec![("reasoning_effort", Json::str("high"))],
            Self::XHigh => vec![("reasoning_effort", Json::str("xhigh"))],
        }
    }
}

pub fn render(messages: &[Message<'_>], effort: Effort) -> Result<String, String> {
    render_with_tools(messages, effort, &[])
}

/// Adapt a flat Responses function object to the `{"type": "function", "function": {...}}` form the template
/// prints. Field order is the template-conventional one; the parameter schema keeps [`Json::from_schema_value`] order.
pub fn chat_tool(tool: &Plain) -> Result<Json, String> {
    let name = tool
        .get("name")
        .and_then(Plain::as_str)
        .ok_or("tool needs a name")?;
    let mut function = vec![("name".to_owned(), Json::str(name))];
    if let Some(description) = tool.get("description").and_then(Plain::as_str) {
        function.push(("description".to_owned(), Json::str(description)));
    }
    if let Some(parameters) = tool.get("parameters") {
        function.push(("parameters".to_owned(), Json::from_schema_value(parameters)));
    }
    if let Some(strict) = tool.get("strict") {
        function.push(("strict".to_owned(), Json::from_schema_value(strict)));
    }
    Ok(Json::object([
        ("type", Json::str("function")),
        ("function", Json::Object(function)),
    ]))
}

pub fn render_with_tools(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Plain],
) -> Result<String, String> {
    render_with_images(messages, effort, tools).map(|(prompt, _)| prompt)
}

/// `STRATA_REFERENCE_RENDER=1` sends every prompt through the Jinja template (no native fast path).
fn reference_render() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_REFERENCE_RENDER").is_some_and(|v| v == "1"))
}

/// The prompt of a text-only conversation without running the Jinja template over the history.
///
/// For the pinned template a message after the leading system/developer ones renders to text that depends on that message
/// alone, because `preserve_thinking` is never set (an assistant turn always keeps its `<think>` block):
///
/// ```text
/// user:      <|im_start|>user\n{content|trim}<|im_end|>\n
/// assistant: <|im_start|>assistant\n<think>\n{reasoning|trim}\n</think>\n\n{content|trim}<|im_end|>\n
/// ```
///
/// and what comes before them (the tools, the reasoning instruction, the merged system text) depends only on the leading
/// system messages, the tools and the effort, so the template renders just that part, with the history left out. The
/// generation prompt is the template's own closing lines. The result is the template's output byte for byte
/// (`native_render_equals_the_template` renders thousands of random conversations both ways); pictures take the template.
fn render_native(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Json],
) -> Result<String, String> {
    let leading = messages
        .iter()
        .take_while(|message| matches!(message.role, Role::System | Role::Developer))
        .count();
    let object = |message: &Message<'_>| {
        let mut fields = vec![
            ("role".to_owned(), Json::str(message.role.name())),
            ("content".to_owned(), Json::str(message.content)),
        ];
        if let Some(reasoning) = message.reasoning {
            fields.push(("reasoning_content".to_owned(), Json::str(reasoning)));
        }
        Json::Object(fields)
    };
    // The template refuses an empty message list, so a conversation without system messages gets a placeholder user turn whose
    // exact output is cut off again.
    const PLACEHOLDER: &str = "<|im_start|>user\n<|im_end|>\n";
    let head: Vec<Json> = if leading == 0 {
        vec![Json::object([
            ("role", Json::str("user")),
            ("content", Json::str("")),
        ])]
    } else {
        messages[..leading].iter().map(object).collect()
    };
    let mut prompt = pinned().render(&ChatInput {
        messages: &head,
        tools: (!tools.is_empty()).then_some(tools),
        add_generation_prompt: false,
        kwargs: effort.kwargs(),
    })?;
    if leading == 0 {
        prompt = prompt
            .strip_suffix(PLACEHOLDER)
            .ok_or("the chat template changed its output for an empty user turn")?
            .to_owned();
    }
    let rest = &messages[leading..];
    prompt.reserve(
        rest.iter()
            .map(|m| m.content.len() + m.reasoning.map_or(0, str::len) + 64)
            .sum::<usize>()
            + 64,
    );
    for message in rest {
        let content = message.content.trim_matches(py_space);
        match message.role {
            Role::User => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(content);
                prompt.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                prompt.push_str("<|im_start|>assistant\n<think>\n");
                prompt.push_str(message.reasoning.unwrap_or("").trim_matches(py_space));
                prompt.push_str("\n</think>\n\n");
                prompt.push_str(content);
                prompt.push_str("<|im_end|>\n");
            }
            Role::System | Role::Developer => {
                return Err("System message must be at the beginning.".into());
            }
        }
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt.push_str(if matches!(effort, Effort::None) {
        "<think>\n\n</think>\n\n"
    } else {
        "<think>\n"
    });
    Ok(prompt)
}

/// The typed counterpart of [`without_empty_assistant_turns`].
fn without_empty_turns<'a>(messages: &[Message<'a>]) -> Vec<Message<'a>> {
    messages
        .iter()
        .enumerate()
        .filter(|(index, message)| {
            index + 1 == messages.len() || keep_empty_turns() || !message.is_empty_assistant_turn()
        })
        .map(|(_, message)| *message)
        .collect()
}

/// [`render_with_tools`] and the sources of the pictures the prompt contains, in prompt order (`images_of`).
pub fn render_with_images(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Plain],
) -> Result<(String, Vec<String>), String> {
    if messages.is_empty() {
        return Err("prompt needs a message".into());
    }
    // The template never sees a completed empty assistant turn (`without_empty_assistant_turns`); the checks below and the native
    // renderer work on the same list.
    let kept = without_empty_turns(messages);
    let messages = kept.as_slice();
    let first_non_system = messages
        .iter()
        .position(|message| !matches!(message.role, Role::System | Role::Developer))
        .unwrap_or(messages.len());
    if first_non_system == messages.len()
        || messages[first_non_system..]
            .iter()
            .any(|message| matches!(message.role, Role::System | Role::Developer))
    {
        return Err("system and developer messages must be at the beginning".into());
    }
    if messages
        .last()
        .is_none_or(|message| message.role != Role::User)
    {
        return Err("generation needs a final user message".into());
    }
    if !reference_render() && messages.iter().all(|message| message.parts.is_none()) {
        let tools = tools.iter().map(chat_tool).collect::<Result<Vec<_>, _>>()?;
        return render_native(messages, effort, &tools).map(|prompt| (prompt, Vec::new()));
    }
    render_via_template(messages, effort, tools)
}

/// The whole conversation through the Jinja template (the reference the native renderer is tested against).
fn render_via_template(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Plain],
) -> Result<(String, Vec<String>), String> {
    let chat: Vec<Json> = messages
        .iter()
        .map(|message| {
            let content = match message.parts {
                None => Json::str(message.content),
                Some(parts) => Json::Array(
                    parts
                        .iter()
                        .map(|part| match part {
                            Part::Text(text) => Json::object([
                                ("type", Json::str("text")),
                                ("text", Json::str(text)),
                            ]),
                            Part::Image(source) => Json::object([
                                ("type", Json::str("image")),
                                ("source", Json::str(source)),
                            ]),
                        })
                        .collect(),
                ),
            };
            let mut fields = vec![
                ("role".to_owned(), Json::str(message.role.name())),
                ("content".to_owned(), content),
            ];
            if let Some(reasoning) = message.reasoning {
                fields.push(("reasoning_content".to_owned(), Json::str(reasoning)));
            }
            Json::Object(fields)
        })
        .collect();
    let images = messages
        .iter()
        .flat_map(|message| message.parts.unwrap_or(&[]))
        .filter_map(|part| match part {
            Part::Image(source) => Some(source.clone()),
            Part::Text(_) => None,
        })
        .collect();
    let tools = tools.iter().map(chat_tool).collect::<Result<Vec<_>, _>>()?;
    pinned()
        .render(&ChatInput {
            messages: &chat,
            tools: (!tools.is_empty()).then_some(&tools),
            add_generation_prompt: true,
            kwargs: effort.kwargs(),
        })
        .map(|prompt| (prompt, images))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Deserialize)]
    struct Case {
        name: String,
        messages: Vec<Json>,
        #[serde(default)]
        tools: Option<Vec<Json>>,
        #[serde(default)]
        add_generation_prompt: Option<bool>,
        #[serde(default)]
        enable_thinking: Option<bool>,
        rendered: String,
        hf: String,
        error: Option<String>,
    }

    fn golden() -> Vec<Case> {
        serde_json::from_str(include_str!(
            "../../../engine/strata/serve/chat_golden.json"
        ))
        .unwrap()
    }

    /// All ten cases of `serve/chat_golden.json`, straight through the Jinja template: system merging, tool
    /// definitions, assistant `tool_calls` with mapping arguments, `tool` messages, thinking on and off, and no
    /// generation prompt.
    #[test]
    fn all_ten_golden_cases_render_byte_for_byte() {
        let cases = golden();
        assert_eq!(cases.len(), 10);
        for case in cases {
            assert!(case.error.is_none(), "{}", case.name);
            assert_eq!(case.rendered, case.hf, "{}", case.name);
            let kwargs = case
                .enable_thinking
                .map(|b| ("enable_thinking", Json::Bool(b)))
                .into_iter()
                .collect();
            let got = pinned()
                .render(&ChatInput {
                    messages: &case.messages,
                    tools: case.tools.as_deref(),
                    add_generation_prompt: case.add_generation_prompt.unwrap_or(true),
                    kwargs,
                })
                .unwrap_or_else(|e| panic!("{}: {e}", case.name));
            assert_eq!(got, case.rendered, "{}", case.name);
        }
    }

    #[test]
    fn typed_text_prompts_match_the_golden_bytes() {
        let cases = golden();
        for name in [
            "single user",
            "system + user",
            "multi-turn",
            "assistant with thinking",
            "unicode content",
            "empty user",
            "whitespace and newlines",
            "thinking disabled",
        ] {
            let case = cases.iter().find(|case| case.name == name).unwrap();
            let messages = case
                .messages
                .iter()
                .map(|message| Message {
                    role: match message.get("role") {
                        Some(Json::String(role)) => match role.as_str() {
                            "system" => Role::System,
                            "developer" => Role::Developer,
                            "user" => Role::User,
                            "assistant" => Role::Assistant,
                            role => panic!("unsupported role: {role}"),
                        },
                        _ => panic!("role"),
                    },
                    content: match message.get("content") {
                        Some(Json::String(text)) => text,
                        _ => panic!("content"),
                    },
                    reasoning: match message.get("reasoning_content") {
                        Some(Json::String(text)) => Some(text),
                        _ => None,
                    },
                    parts: None,
                })
                .collect::<Vec<_>>();
            let effort = if name == "thinking disabled" {
                Effort::None
            } else {
                Effort::XHigh
            };
            assert_eq!(render(&messages, effort).unwrap(), case.rendered, "{name}");
        }
    }

    /// Random text-only conversations (white space of every kind at the edges of contents, empty contents and reasoning,
    /// template-looking text, special-token text, non-ASCII), all efforts, with and without system messages and tools:
    /// the native renderer and the template produce the same bytes (or the same error).
    #[test]
    fn native_render_equals_the_template() {
        struct Rng(u64);
        impl Rng {
            fn below(&mut self, n: usize) -> usize {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 % n as u64) as usize
            }
        }
        const ATOMS: &[&str] = &[
            "",
            " ",
            "  ",
            "\n",
            "\n\n",
            "\t",
            "\r\n",
            "\u{a0}",
            "\u{2003}",
            "\u{1c}",
            "\u{85}",
            "\u{200b}",
            "word",
            "a b",
            "{{ x }}",
            "{% if %}",
            "{# c #}",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "<tool_response>",
            "\u{fc}\u{4e2d}\u{6587}\u{1f600}",
            "\"quoted\"",
            "back\\slash",
            "0",
            "-1.5e10",
            "null",
            "[1, 2]",
            "{\"a\": 1}",
        ];
        let tools_pool = [
            json!({"type":"function","name":"exec","description":"Run a command","parameters":{"type":"object","properties":{"cmd":{"type":"string"},"n":{"type":"number"}},"required":["cmd"]}}),
            json!({"type":"function","name":"plan","parameters":{"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"step":{"type":"string"}}}}}},"strict":false}),
            json!({"type":"function","name":"bare"}),
        ];
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let text = |rng: &mut Rng| {
            (0..rng.below(5))
                .map(|_| ATOMS[rng.below(ATOMS.len())])
                .collect::<String>()
        };
        for case in 0..4000 {
            let mut storage: Vec<(Role, String, Option<String>)> = Vec::new();
            for _ in 0..rng.below(3) {
                let role = if rng.below(2) == 0 {
                    Role::System
                } else {
                    Role::Developer
                };
                storage.push((role, text(&mut rng), None));
            }
            for _ in 0..rng.below(5) {
                let role = if rng.below(2) == 0 {
                    Role::User
                } else {
                    Role::Assistant
                };
                let reasoning = (rng.below(2) == 0).then(|| text(&mut rng));
                storage.push((
                    role,
                    text(&mut rng),
                    if role == Role::Assistant {
                        reasoning
                    } else {
                        None
                    },
                ));
            }
            storage.push((Role::User, text(&mut rng), None));
            let messages: Vec<Message<'_>> = storage
                .iter()
                .map(|(role, content, reasoning)| Message {
                    role: *role,
                    content,
                    reasoning: reasoning.as_deref(),
                    parts: None,
                })
                .collect();
            let tools: Vec<Plain> = tools_pool.iter().take(rng.below(4)).cloned().collect();
            let effort = [
                Effort::None,
                Effort::Low,
                Effort::Medium,
                Effort::High,
                Effort::XHigh,
            ][rng.below(5)];
            let reference =
                render_via_template(&messages, effort, &tools).map(|(prompt, _)| prompt);
            let chat_tools = tools
                .iter()
                .map(chat_tool)
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            let native = render_native(&without_empty_turns(&messages), effort, &chat_tools);
            assert_eq!(
                native,
                reference,
                "case {case}: {storage:?} {effort:?} tools {}",
                tools.len()
            );
        }
    }

    #[test]
    fn flattened_tool_continuation_matches_the_golden_bytes() {
        let case = golden()
            .into_iter()
            .find(|c| c.name == "tool call and response")
            .unwrap();
        let function = case.tools.as_ref().unwrap()[0].get("function").unwrap();
        let tools = [json!({
            "type":"function",
            "name": serde_json::to_value(function.get("name")).unwrap(),
            "description": serde_json::to_value(function.get("description")).unwrap(),
            "parameters": serde_json::to_value(function.get("parameters")).unwrap(),
        })];
        let user = |content| Message {
            role: Role::User,
            content,
            reasoning: None,
            parts: None,
        };
        let messages = [
            user("Weather in Oslo?"),
            Message {
                role: Role::Assistant,
                content: "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
                reasoning: None,
                parts: None,
            },
            user("<tool_response>\n{\"temp\": 3}\n</tool_response>"),
            user("And in Bergen?"),
        ];
        assert_eq!(
            render_with_tools(&messages, Effort::XHigh, &tools).unwrap(),
            case.rendered
        );
    }

    /// Strata 0.1.50 `ChatTemplate.render` (#843): completed empty assistant turns are not rendered, the final message is kept
    /// whatever it is, and a reasoning content does not keep a turn. The expectation is the unmodified `serve/frontend.py`'s
    /// (`scripts/offline/diff_chat_template.py` runs the same comparison over thousands of generated conversations).
    #[test]
    fn completed_empty_assistant_turns_are_not_rendered() {
        let head = "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n";
        let user = |content| Json::object([("role", Json::str("user")), ("content", content)]);
        let assistant = |content, extra: Vec<(&str, Json)>| {
            let mut fields = vec![("role", Json::str("assistant")), ("content", content)];
            fields.extend(extra);
            Json::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        };
        let render = |messages: &[Json]| {
            pinned()
                .render(&ChatInput {
                    messages,
                    tools: None,
                    add_generation_prompt: false,
                    kwargs: vec![("reasoning_effort", Json::str("xhigh"))],
                })
                .unwrap()
        };
        let tail =
            format!("{head}<|im_start|>user\nhi<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n");
        // null, empty, blank, text-less list content and a reasoning-only turn all vanish between the two user turns
        for dropped in [
            assistant(Json::Null, vec![]),
            assistant(Json::str(""), vec![]),
            assistant(Json::str(" \n\u{3000}"), vec![]),
            assistant(Json::Array(vec![]), vec![]),
            assistant(
                Json::str(""),
                vec![("reasoning_content", Json::str("thought"))],
            ),
            assistant(Json::str(""), vec![("tool_calls", Json::Array(vec![]))]),
        ] {
            let got = render(&[
                user(Json::str("hi")),
                dropped.clone(),
                user(Json::str("again")),
            ]);
            assert_eq!(got, tail, "{dropped:?}");
        }
        // kept: a tool call, a picture, and the final message
        let call = assistant(
            Json::str(""),
            vec![(
                "tool_calls",
                Json::Array(vec![Json::object([("name", Json::str("f"))])]),
            )],
        );
        let got = render(&[user(Json::str("hi")), call, user(Json::str("again"))]);
        assert_eq!(got.matches("<|im_start|>assistant").count(), 1, "{got}");
        let picture = assistant(
            Json::Array(vec![Json::object([("type", Json::str("image"))])]),
            vec![],
        );
        let got = render(&[user(Json::str("hi")), picture, user(Json::str("again"))]);
        assert!(got.contains("<|vision_start|>"), "{got}");
        let got = render(&[user(Json::str("hi")), assistant(Json::Null, vec![])]);
        assert_eq!(got.matches("<|im_start|>assistant").count(), 1, "{got}");
        // a content Python cannot iterate fails the render instead of being dropped
        let error = pinned().render(&ChatInput {
            messages: &[
                user(Json::str("hi")),
                assistant(Json::Number(42.into()), vec![]),
                user(Json::str("again")),
            ],
            tools: None,
            add_generation_prompt: false,
            kwargs: vec![],
        });
        assert!(error.is_err());
        // the typed path takes the same turns out, native renderer included
        let typed = |role, content| Message {
            role,
            content,
            reasoning: Some("thought"),
            parts: None,
        };
        let messages = [
            typed(Role::User, "hi"),
            typed(Role::Assistant, " "),
            typed(Role::User, "again"),
        ];
        let native = render_with_tools(&messages, Effort::XHigh, &[]).unwrap();
        assert_eq!(native, format!("{tail}<|im_start|>assistant\n<think>\n"));
        assert_eq!(
            render_via_template(&messages, Effort::XHigh, &[])
                .unwrap()
                .0,
            native
        );
    }

    #[test]
    fn rejects_unrepresentable_message_order() {
        let system = Message {
            role: Role::System,
            content: "rules",
            reasoning: None,
            parts: None,
        };
        let user = Message {
            role: Role::User,
            content: "question",
            reasoning: None,
            parts: None,
        };
        assert!(render(&[user, system], Effort::XHigh).is_err());
        assert!(render(&[system], Effort::XHigh).is_err());
        assert!(render(&[], Effort::XHigh).is_err());
    }

    #[test]
    fn efforts_select_the_template_instructions() {
        let user = [Message {
            role: Role::User,
            content: "hi",
            reasoning: None,
            parts: None,
        }];
        let text = |effort| render(&user, effort).unwrap();
        assert!(text(Effort::XHigh).contains("Reasoning effort is set to xhigh."));
        assert!(text(Effort::High).contains("Reasoning effort is set to xhigh."));
        assert!(text(Effort::Low).contains("Reasoning effort is set to low."));
        assert_eq!(
            text(Effort::Medium),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert_eq!(
            text(Effort::None),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn raise_exception_surfaces_the_template_message() {
        let messages = [Json::object([
            ("role", Json::str("tool")),
            ("content", Json::str("x")),
        ])];
        let bad = pinned().render(&ChatInput {
            messages: &[Json::object([
                ("role", Json::str("robot")),
                ("content", Json::str("x")),
            ])],
            tools: None,
            add_generation_prompt: true,
            kwargs: vec![],
        });
        assert_eq!(bad.unwrap_err(), "Unexpected message role.");
        let effort = pinned().render(&ChatInput {
            messages: &[Json::object([
                ("role", Json::str("user")),
                ("content", Json::str("x")),
            ])],
            tools: None,
            add_generation_prompt: true,
            kwargs: vec![("reasoning_effort", Json::str("extreme"))],
        });
        assert_eq!(
            effort.unwrap_err(),
            "Unexpected reasoning effort extreme. Supported types are xhigh (default), medium, and low."
        );
        let _ = messages;
    }

    #[test]
    fn tojson_matches_python_json_dumps() {
        let renderer = Renderer::new("{{ value | tojson }}").unwrap();
        let render = |json: &str| {
            let value: Json = serde_json::from_str(json).unwrap();
            let mut context = BTreeMap::new();
            context.insert("value", Value::from_serialize(&value));
            renderer
                .env
                .get_template("chat")
                .unwrap()
                .render(&context)
                .unwrap()
        };
        assert_eq!(
            render(r#"{"b": 1, "a": [1.0, 2.5, "x\ny"], "c": null, "d": true}"#),
            r#"{"b": 1, "a": [1.0, 2.5, "x\ny"], "c": null, "d": true}"#
        );
        assert_eq!(
            render(r#"["é", "\u0001", "\u007f", "😀", "\u2028"]"#),
            "[\"é\", \"\\u0001\", \"\u{7f}\", \"😀\", \"\u{2028}\"]"
        );
        assert_eq!(
            render("[1e16, 1e15, 1.5e-5, 0.0001, 123456789012345680000.0, -0.0, 100.0]"),
            "[1e+16, 1000000000000000.0, 1.5e-05, 0.0001, 1.2345678901234568e+20, -0.0, 100.0]"
        );
        assert_eq!(
            render("[18446744073709551615, -9223372036854775808]"),
            "[18446744073709551615, -9223372036854775808]"
        );
    }

    #[test]
    fn trim_is_pythons_strip() {
        let renderer = Renderer::new("[{{ value | trim }}]").unwrap();
        let render = |text: &str| {
            let mut context = BTreeMap::new();
            context.insert("value", Value::from(text));
            renderer
                .env
                .get_template("chat")
                .unwrap()
                .render(&context)
                .unwrap()
        };
        // U+001C..U+001F are whitespace to Python's str.strip() but not to Unicode White_Space
        assert_eq!(render("\u{1c}\u{1f} a b \u{a0}\u{3000}\n"), "[a b]");
    }

    #[test]
    fn objects_keep_the_order_they_were_written_in() {
        let tools: Vec<Json> =
            serde_json::from_str(r#"[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":{"y":2,"b":3}}}}]"#)
                .unwrap();
        let out = pinned()
            .render(&ChatInput {
                messages: &[Json::object([
                    ("role", Json::str("user")),
                    ("content", Json::str("x")),
                ])],
                tools: Some(&tools),
                add_generation_prompt: true,
                kwargs: vec![("enable_thinking", Json::Bool(false))],
            })
            .unwrap();
        assert!(out.contains(r#"{"type": "function", "function": {"name": "f", "parameters": {"z": 1, "a": {"y": 2, "b": 3}}}}"#), "{out}");
    }
}
