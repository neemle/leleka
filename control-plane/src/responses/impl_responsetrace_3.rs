//! Moved out of the parent module by STRA-338: impl ResponseTrace (3), fn validate_text_format, fn tool_schema_accepted, fn reject_remote_refs, fn text_part, impl Emitter.

#[allow(unused_imports)]
use super::*;

impl ResponseTrace {
    pub fn sse_frames(&self) -> Vec<String> {
        self.events
            .iter()
            .map(|event| {
                format!(
                    "event: {}\ndata: {}\n\n",
                    event["type"].as_str().unwrap_or("error"),
                    event
                )
            })
            .collect()
    }
}

pub(super) fn validate_text_format(request: &CreateRequest, text: &str) -> Result<(), String> {
    let Some(options) = &request.text else {
        return Ok(());
    };
    match &options.format {
        TextFormat::Text => Ok(()),
        TextFormat::JsonObject => {
            if serde_json::from_str::<Value>(text).is_ok_and(|value| value.is_object()) {
                Ok(())
            } else {
                Err("text.format requires a JSON object".to_owned())
            }
        }
        TextFormat::JsonSchema { schema, .. } => {
            reject_remote_refs(schema)?;
            let validator = jsonschema::validator_for(schema)
                .map_err(|error| format!("invalid text.format schema: {error}"))?;
            let value: Value = serde_json::from_str(text)
                .map_err(|error| format!("text.format output is not JSON: {error}"))?;
            validator
                .validate(&value)
                .map_err(|error| format!("text.format output violates schema: {error}"))
        }
    }
}

/// Whether a tool's `parameters` is a local, valid object schema. The answer depends on the schema alone, and a coding agent
/// sends the same dozen tool schemas with every request (validated three times per request), so it is remembered by the
/// schema's compact text instead of compiling a validator each time.
pub(super) fn tool_schema_accepted(parameters: &Value) -> bool {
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

pub(super) fn reject_remote_refs(value: &Value) -> Result<(), String> {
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

pub(super) fn text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

impl Emitter {
    pub(super) fn push(&mut self, kind: &'static str, fields: Value) {
        let mut fields = fields
            .as_object()
            .cloned()
            .expect("event fields are an object");
        fields.insert("type".to_owned(), json!(kind));
        fields.insert("sequence_number".to_owned(), json!(self.events.len()));
        self.events.push(Value::Object(fields));
    }
}
