//! Moved out of the parent module by STRA-338: fn result_text, fn group_thousands, fn clean.

#[allow(unused_imports)]
use super::*;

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
        let text = |key: &str| {
            block
                .get(key)
                .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
                .unwrap_or_default()
        };
        match block.get("type").and_then(Value::as_str) {
            Some("text") => parts.push(text("text")),
            Some("resource") => {
                let resource = block.get("resource").and_then(Value::as_object);
                parts.push(match resource.and_then(|r| r.get("text")) {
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
                });
            }
            Some("resource_link") => parts.push(
                format!("[resource link: {} {}]", text("name"), text("uri")).replace("  ", " "),
            ),
            Some(kind @ ("image" | "audio")) => {
                let size = block
                    .get("data")
                    .and_then(Value::as_str)
                    .map_or(0, str::len)
                    * 3
                    / 4;
                parts.push(format!(
                    "[{kind} ({}, {} bytes): not shown to the model]",
                    block.get("mimeType").and_then(Value::as_str).unwrap_or("?"),
                    group_thousands(size)
                ));
            }
            _ => parts.push(Value::Object(block.clone()).to_string()),
        }
    }
    if parts.is_empty()
        && let Some(structured) = result.get("structuredContent").filter(|v| !v.is_null())
    {
        parts.push(structured.to_string());
    }
    parts.join("\n")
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
