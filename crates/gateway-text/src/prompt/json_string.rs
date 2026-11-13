//! Functions: `json_string`, `short_escape`, `push_json_char`, `write_json` and 12 more.
//! Split out of `prompt` to keep its files under the line limit.

use super::{Error, ErrorKind, Json, Kwargs, State, Value, ValueKind, py_space, python_float};

pub(super) fn json_string(text: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        push_json_char(c, ensure_ascii, out);
    }
    out.push('"');
}

/// The two-character escape JSON has for `c`, if it has one.
fn short_escape(c: char) -> Option<&'static str> {
    Some(match c {
        '"' => "\\\"",
        '\\' => "\\\\",
        '\n' => "\\n",
        '\r' => "\\r",
        '\t' => "\\t",
        '\u{8}' => "\\b",
        '\u{c}' => "\\f",
        _ => return None,
    })
}

fn push_json_char(c: char, ensure_ascii: bool, out: &mut String) {
    if let Some(escape) = short_escape(c) {
        out.push_str(escape);
    } else if (c as u32) < 0x20 {
        out.push_str(&format!("\\u{:04x}", c as u32));
    } else if ensure_ascii && !c.is_ascii() {
        let mut units = [0u16; 2];
        for unit in c.encode_utf16(&mut units) {
            out.push_str(&format!("\\u{unit:04x}"));
        }
    } else {
        out.push(c);
    }
}

pub(super) fn write_json(value: &Value, sort_keys: bool, ensure_ascii: bool, out: &mut String) -> Result<(), Error> {
    match value.kind() {
        ValueKind::None | ValueKind::Bool => out.push_str(json_literal(value)),
        ValueKind::Number => write_number(value, out)?,
        ValueKind::String => json_string(value.as_str().unwrap_or_default(), ensure_ascii, out),
        ValueKind::Seq | ValueKind::Iterable => write_array(value, sort_keys, ensure_ascii, out)?,
        ValueKind::Map => write_object(value, sort_keys, ensure_ascii, out)?,
        other => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("Object of type {other:?} is not JSON serializable"),
            ));
        }
    }
    Ok(())
}

/// `null`, `true` or `false`.
fn json_literal(value: &Value) -> &'static str {
    match value.kind() {
        ValueKind::None => "null",
        _ if value.is_true() => "true",
        _ => "false",
    }
}

fn write_number(value: &Value, out: &mut String) -> Result<(), Error> {
    if value.is_integer() {
        out.push_str(&value.to_string());
        return Ok(());
    }
    let float = f64::try_from(value.clone())?;
    if float.is_finite() {
        out.push_str(&python_float(float));
    } else if float.is_nan() {
        out.push_str("NaN");
    } else if float > 0.0 {
        out.push_str("Infinity");
    } else {
        out.push_str("-Infinity");
    }
    Ok(())
}

fn write_array(value: &Value, sort_keys: bool, ensure_ascii: bool, out: &mut String) -> Result<(), Error> {
    out.push('[');
    for (at, item) in value.try_iter()?.enumerate() {
        if at > 0 {
            out.push_str(", ");
        }
        write_json(&item, sort_keys, ensure_ascii, out)?;
    }
    out.push(']');
    Ok(())
}

fn write_object(value: &Value, sort_keys: bool, ensure_ascii: bool, out: &mut String) -> Result<(), Error> {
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
            return Err(Error::new(ErrorKind::InvalidOperation, "tojson keys must be strings"));
        };
        json_string(name, ensure_ascii, out);
        out.push_str(": ");
        write_json(&value.get_item(key)?, sort_keys, ensure_ascii, out)?;
    }
    out.push('}');
    Ok(())
}

/// The server's `tojson`: `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
pub(super) fn tojson(_state: &State, value: Value, kwargs: Kwargs) -> Result<String, Error> {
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

/// `STRATA_KEEP_EMPTY_TURNS=1` renders completed empty assistant turns as before (`ChatTemplate.render`).
pub(super) fn keep_empty_turns() -> bool {
    std::env::var_os("STRATA_KEEP_EMPTY_TURNS").is_some_and(|v| v == "1")
}

/// `serve/frontend.py` `_text_of`, as far as the emptiness test needs it: the text of a message's content, or the
/// `TypeError` Python raises for a content it cannot iterate (a number or a boolean). A string is itself, a list joins
/// the `text` of its text parts (type `text`, `input_text` or no type), an object is iterated by key (no part is a
/// dict, so its text is empty).
pub(super) fn content_text(content: Option<&Json>) -> Result<String, String> {
    match content {
        None | Some(Json::Null) | Some(Json::Object(_)) => Ok(String::new()),
        Some(Json::String(text)) => Ok(text.clone()),
        Some(Json::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let Json::Object(_) = part else { continue };
                if !is_text_part(part) {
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

/// A part of type `text`, `input_text` or no type.
fn is_text_part(part: &Json) -> bool {
    match part.get("type") {
        None | Some(Json::Null) => true,
        Some(Json::String(kind)) => kind == "text" || kind == "input_text",
        Some(_) => false,
    }
}

/// `serve/frontend.py` `_has_image`: a list content with an `image_url`, `input_image` or `image` part.
pub(super) fn content_has_image(content: Option<&Json>) -> bool {
    let Some(Json::Array(parts)) = content else {
        return false;
    };
    parts.iter().any(|part| {
        matches!(part.get("type"), Some(Json::String(t)) if matches!(t.as_str(), "image_url" | "input_image" | "image"))
    })
}

/// Python truthiness of a JSON value (`not m.get("tool_calls")`).
pub(super) fn truthy(value: Option<&Json>) -> bool {
    match value {
        None | Some(Json::Null) | Some(Json::Bool(false)) => false,
        Some(Json::Bool(true)) => true,
        Some(Json::Number(n)) => n.as_f64().is_none_or(|f| f != 0.0),
        Some(Json::String(s)) => !s.is_empty(),
        Some(Json::Array(items)) => !items.is_empty(),
        Some(Json::Object(fields)) => !fields.is_empty(),
    }
}

/// A completed empty assistant turn: an assistant message with no text (after `str.strip`), no picture and no tool
/// calls. A reasoning content does not keep it.
pub(super) fn is_empty_assistant_turn(message: &Json) -> Result<bool, String> {
    if !matches!(message.get("role"), Some(Json::String(role)) if role == "assistant") {
        return Ok(false);
    }
    let content = message.get("content");
    Ok(content_text(content)?.trim_matches(py_space).is_empty()
        && !content_has_image(content)
        && !truthy(message.get("tool_calls")))
}

/// `ChatTemplate.render` (serve/frontend.py, Strata 0.1.50, #843): "Do not use completed empty assistant turns as
/// examples for the next reply. Keep the final message." The template sees the list without them;
/// `STRATA_KEEP_EMPTY_TURNS=1` keeps them.
pub(super) fn without_empty_assistant_turns(messages: &[Json]) -> Result<Vec<Json>, String> {
    let mut kept = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        if index + 1 == messages.len() || keep_empty_turns() || !is_empty_assistant_turn(message)? {
            kept.push(message.clone());
        }
    }
    Ok(kept)
}
