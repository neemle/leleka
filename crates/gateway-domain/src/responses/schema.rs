//! JSON Schema acceptance: tool parameter schemas and `text.format` schemas must be local and valid.

use serde_json::Value;
use std::collections::HashMap;

/// Whether a tool's `parameters` is a local, valid object schema. The answer depends on the schema alone, and a coding agent
/// sends the same dozen tool schemas with every request (validated three times per request), so it is remembered by the
/// schema's compact text instead of compiling a validator each time.
pub fn tool_schema_accepted(parameters: &Value) -> bool {
    use std::sync::{Mutex, OnceLock};
    static MEMO: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    let key = parameters.to_string();
    let memo = MEMO.get_or_init(Default::default);
    if let Some(known) = memo.lock().ok().and_then(|memo| memo.get(&key).copied()) {
        return known;
    }
    let accepted = parameters.get("type").and_then(Value::as_str) == Some("object")
        && reject_remote_refs(parameters).is_ok()
        && jsonschema::validator_for(parameters).is_ok();
    if let Ok(mut memo) = memo.lock() {
        if memo.len() >= 512 {
            memo.clear();
        }
        memo.insert(key, accepted);
    }
    accepted
}

pub fn reject_remote_refs(value: &Value) -> Result<(), String> {
    match value {
        Value::Object(fields) => {
            for key in ["$ref", "$dynamicRef", "$recursiveRef"] {
                if fields
                    .get(key)
                    .and_then(Value::as_str)
                    .is_some_and(|reference| !reference.starts_with('#'))
                {
                    return Err(format!("text.format schema cannot use external {key}"));
                }
            }
            for child in fields.values() {
                reject_remote_refs(child)?;
            }
        }
        Value::Array(values) => {
            for child in values {
                reject_remote_refs(child)?;
            }
        }
        _ => {}
    }
    Ok(())
}
