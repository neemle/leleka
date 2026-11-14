//! Turns an MCP tool result into the text the model reads: text blocks as they are, other block kinds (images,
//! resources) named. Also two small text helpers of the hub: cleaning a tool name and grouping digits of a count.

use super::{Map, Value};

// ------------------------------------------------------------------------------------------------ the hub

/// `result_text`: an MCP tool result as the text the model reads - text blocks as they are, other
/// blocks named.
pub fn result_text(result: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    for block in result
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(block) = block.as_object() else {
            continue;
        };
        parts.push(block_text(block));
    }
    if parts.is_empty()
        && let Some(structured) = result.get("structuredContent").filter(|v| !v.is_null())
    {
        parts.push(structured.to_string());
    }
    parts.join("\n")
}

/// A string field as it is, any other value as its JSON text, a missing one as nothing.
fn field_text(block: &Map<String, Value>, key: &str) -> String {
    block
        .get(key)
        .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
        .unwrap_or_default()
}

/// One content block as the line the model reads.
fn block_text(block: &Map<String, Value>) -> String {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => field_text(block, "text"),
        Some("resource") => resource_text(block),
        Some("resource_link") => format!(
            "[resource link: {} {}]",
            field_text(block, "name"),
            field_text(block, "uri")
        )
        .replace("  ", " "),
        Some(kind @ ("image" | "audio")) => media_text(block, kind),
        _ => Value::Object(block.clone()).to_string(),
    }
}

/// An embedded resource: its text, or a note that it is not shown.
fn resource_text(block: &Map<String, Value>) -> String {
    let resource = block.get("resource").and_then(Value::as_object);
    match resource.and_then(|r| r.get("text")) {
        Some(v) => v.as_str().map_or_else(|| v.to_string(), str::to_owned),
        None => format!(
            "[resource {} ({}), not shown]",
            resource
                .and_then(|r| r.get("uri"))
                .and_then(Value::as_str)
                .unwrap_or(""),
            resource
                .and_then(|r| r.get("mimeType"))
                .and_then(Value::as_str)
                .unwrap_or("binary")
        ),
    }
}

/// An image or audio block: named with its type and size, never shown.
fn media_text(block: &Map<String, Value>, kind: &str) -> String {
    let size = block
        .get("data")
        .and_then(Value::as_str)
        .map_or(0, str::len)
        * 3
        / 4;
    format!(
        "[{kind} ({}, {} bytes): not shown to the model]",
        block.get("mimeType").and_then(Value::as_str).unwrap_or("?"),
        group_thousands(size)
    )
}

/// Python's `f"{n:,}"`.
pub(super) fn group_thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub(super) fn clean(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "x".into()
    } else {
        cleaned
    }
}
