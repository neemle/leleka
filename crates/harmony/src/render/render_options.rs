//! Render options and Jinja-compatible helpers of the Harmony chat template: truthiness, tojson output, string
//! concatenation, and rendering of JSON-schema types and required names as TypeScript-like text.

use super::{HarmonyError, Map, NESTED_INDENT, ONE_OF_DEFAULT_INDENT, RenderOptions, Value};

impl RenderOptions {
    pub fn new(current_date: impl Into<String>) -> Self {
        Self {
            current_date: current_date.into(),
            omit_date: false,
            reasoning_effort: "medium".into(),
            model_identity: None,
            add_generation_prompt: true,
            sentinel_markers: false,
        }
    }
}

pub(super) fn err(what: impl Into<String>) -> HarmonyError {
    HarmonyError::InvalidConversation(what.into())
}

// ---- Jinja value semantics used by the template ----

/// Jinja truthiness of an optional JSON value.
pub(super) fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `json.dumps`-style output as minja's `tojson` writes it: ", " and ": " separators, keys in
/// insertion order, non-ASCII characters kept as they are.
pub(crate) fn to_json(v: &Value) -> String {
    let mut out = String::new();
    write_json(v, &mut out);
    out
}

pub(super) fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        write_json_char(c, out);
    }
    out.push('"');
}

fn write_json_char(c: char, out: &mut String) {
    match c {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\u{8}' => out.push_str("\\b"),
        '\u{c}' => out.push_str("\\f"),
        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
        c => out.push(c),
    }
}

pub(super) fn write_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_json_string(s, out),
        Value::Array(a) => write_json_array(a, out),
        Value::Object(o) => write_json_object(o, out),
    }
}

fn write_json_array(a: &[Value], out: &mut String) {
    out.push('[');
    for (i, item) in a.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_json(item, out);
    }
    out.push(']');
}

fn write_json_object(o: &Map<String, Value>, out: &mut String) {
    out.push('{');
    for (i, (k, item)) in o.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_json_string(k, out);
        out.push_str(": ");
        write_json(item, out);
    }
    out.push('}');
}

/// A JSON value as Jinja's string concatenation would take it (only strings concatenate).
pub(super) fn as_concat_str(v: &Value, what: &str) -> Result<String, HarmonyError> {
    match v {
        Value::String(s) => Ok(s.clone()),
        other => Err(err(format!(
            "{what} must be a string to be joined into the prompt, found {}",
            to_json(other)
        ))),
    }
}

pub(super) fn render_type(spec: &Value) -> Result<String, HarmonyError> {
    let get = |k: &str| spec.get(k);
    let ty = get("type");
    if ty.and_then(Value::as_str) == Some("array") {
        return render_array_type(spec);
    }
    if let Some(Value::Array(types)) = ty
        && !types.is_empty()
    {
        return render_type_list(types);
    }
    if truthy(get("oneOf")) {
        return render_one_of(spec);
    }
    match ty.and_then(Value::as_str) {
        Some("string") => render_string_type(spec),
        Some("number") | Some("integer") => Ok("number".to_owned()),
        Some("boolean") => Ok("boolean".to_owned()),
        Some("object") => render_object_type(spec),
        _ => Ok("any".to_owned()),
    }
}

fn render_array_type(spec: &Value) -> Result<String, HarmonyError> {
    let mut out = String::new();
    let items = spec.get("items");
    if truthy(items) {
        out.push_str(&render_array_of(items.expect("truthy"))?);
    } else {
        out.push_str("any[]");
    }
    if truthy(spec.get("nullable")) {
        out.push_str(" | null");
    }
    Ok(out)
}

fn render_array_of(items: &Value) -> Result<String, HarmonyError> {
    Ok(match items.get("type").and_then(Value::as_str) {
        Some("string") => "string[]".to_owned(),
        Some("number") | Some("integer") => "number[]".to_owned(),
        Some("boolean") => "boolean[]".to_owned(),
        _ => {
            let inner = render_type(items)?;
            if inner == "object | object" || inner.chars().count() > 50 {
                "any[]".to_owned()
            } else {
                format!("{inner}[]")
            }
        }
    })
}

/// A list of types such as ["string", "null"].
fn render_type_list(types: &[Value]) -> Result<String, HarmonyError> {
    let names: Vec<String> = types
        .iter()
        .map(|t| as_concat_str(t, "a type name"))
        .collect::<Result<_, _>>()?;
    Ok(if names.len() > 1 {
        names.join(" | ")
    } else {
        names[0].clone()
    })
}

fn render_one_of(spec: &Value) -> Result<String, HarmonyError> {
    // The template tests for object variants with a `set` inside a loop, which does not leak out of
    // the loop in Jinja, so its "any" shortcut never applies: every alternative is rendered.
    let mut out = String::new();
    let variants = spec
        .get("oneOf")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for (i, variant) in variants.iter().enumerate() {
        out.push_str(&render_type(variant)?);
        if truthy(variant.get("description")) {
            out.push_str("// ");
            out.push_str(&as_concat_str(&variant["description"], "a description")?);
        }
        if let Some(default) = variant.get("default") {
            out.push_str(ONE_OF_DEFAULT_INDENT);
            out.push_str("// default: ");
            out.push_str(&to_json(default));
        }
        if i + 1 < variants.len() {
            out.push_str(" | \n");
        }
    }
    Ok(out)
}

fn render_string_type(spec: &Value) -> Result<String, HarmonyError> {
    let en = spec.get("enum");
    if truthy(en) {
        let names: Vec<String> = en
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|v| as_concat_str(v, "an enum value"))
                    .collect()
            })
            .unwrap_or_else(|| Ok(Vec::new()))?;
        return Ok(format!("\"{}\"", names.join("\" | \"")));
    }
    let mut out = String::from("string");
    if truthy(spec.get("nullable")) {
        out.push_str(" | null");
    }
    Ok(out)
}

fn render_object_type(spec: &Value) -> Result<String, HarmonyError> {
    let props = spec.get("properties");
    if !truthy(props) {
        return Ok("object".to_owned());
    }
    let props: &Map<String, Value> = props
        .and_then(Value::as_object)
        .ok_or_else(|| err("properties must be an object"))?;
    let required = required_names(spec)?;
    let mut out = String::from("{\n");
    let last = props.len() - 1;
    for (i, (name, prop)) in props.iter().enumerate() {
        out.push_str(name);
        if !required.contains(name) {
            out.push('?');
        }
        out.push_str(": ");
        out.push('\n');
        out.push_str(NESTED_INDENT);
        out.push_str(&render_type(prop)?);
        if i != last {
            out.push_str(", ");
        }
    }
    out.push('}');
    Ok(out)
}

pub(super) fn required_names(spec: &Value) -> Result<Vec<String>, HarmonyError> {
    match spec.get("required") {
        Some(Value::Array(a)) => a
            .iter()
            .map(|v| as_concat_str(v, "a required name"))
            .collect(),
        _ => Ok(Vec::new()),
    }
}
