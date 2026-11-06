//! The checks that run before anything of a tool-bearing completion is published.
use crate::runtime_tools::ValidatedSegment;
use serde_json::{Map, Value};

const OUTPUT_LIMIT: usize = 8 * 1024 * 1024;
const SEGMENT_LIMIT: usize = 1024;
const CALL_LIMIT: usize = 128;

fn valid_name(value: &Value) -> bool {
    value.as_str().is_some_and(|name| {
        !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
    })
}

pub(super) fn preflight(segments: &[ValidatedSegment]) -> Result<(), &'static str> {
    if segments.len() > SEGMENT_LIMIT {
        return Err("response_limit");
    }
    let mut bytes = 0usize;
    let mut calls = 0usize;
    for segment in segments {
        let size = match segment {
            ValidatedSegment::Text(text) => text_size(text)?,
            ValidatedSegment::Call(item) => {
                calls += 1;
                if calls > CALL_LIMIT {
                    return Err("response_limit");
                }
                measure_checked_call(item)?
            }
        };
        bytes = bytes.checked_add(size).ok_or("response_limit")?;
        if bytes > OUTPUT_LIMIT {
            return Err("response_limit");
        }
    }
    Ok(())
}

fn text_size(text: &str) -> Result<usize, &'static str> {
    if text.len() > OUTPUT_LIMIT {
        return Err("response_limit");
    }
    Ok(text.len())
}

/// Validates one call item and returns the bytes it adds to the response.
fn measure_checked_call(item: &Value) -> Result<usize, &'static str> {
    let fields = item.as_object().ok_or("invalid_tool_item")?;
    let field = call_payload_field(item)?;
    check_call_fields(fields, item, field)?;
    let value = item[field].as_str().ok_or("invalid_tool_item")?;
    if value.len() > OUTPUT_LIMIT {
        return Err("response_limit");
    }
    check_arguments_are_an_object(field, value)?;
    call_byte_size(item, value)
}

/// The field that holds the payload text of a function call or a custom tool call.
fn call_payload_field(item: &Value) -> Result<&'static str, &'static str> {
    match item["type"].as_str() {
        Some("function_call") => Ok("arguments"),
        Some("custom_tool_call") => Ok("input"),
        _ => Err("invalid_tool_item"),
    }
}

fn check_call_fields(
    fields: &Map<String, Value>,
    item: &Value,
    field: &str,
) -> Result<(), &'static str> {
    let unknown_key = fields
        .keys()
        .any(|key| !matches!(key.as_str(), "type" | "name" | "namespace") && key != field);
    if unknown_key
        || !valid_name(&item["name"])
        || item.get("namespace").is_some_and(|v| !valid_name(v))
    {
        return Err("invalid_tool_item");
    }
    Ok(())
}

fn check_arguments_are_an_object(field: &str, value: &str) -> Result<(), &'static str> {
    if field == "arguments" && !serde_json::from_str::<Value>(value).is_ok_and(|v| v.is_object()) {
        return Err("invalid_tool_item");
    }
    Ok(())
}

fn call_byte_size(item: &Value, value: &str) -> Result<usize, &'static str> {
    value
        .len()
        .checked_add(item["name"].as_str().map_or(0, str::len))
        .and_then(|size| {
            size.checked_add(
                item.get("namespace")
                    .and_then(Value::as_str)
                    .map_or(0, str::len),
            )
        })
        .ok_or("response_limit")
}
