//! One message of the request while the prompt is assembled, and the marking of client JSON.

use leleka_gateway_text::prompt::{Part, Role};
use leleka_tokenizer::LiteralMarks;
use serde_json::Value;

/// One message of the request while the prompt is assembled.
pub(crate) struct Owned {
    pub(crate) role: Role,
    pub(crate) content: String,
    pub(crate) reasoning: Option<String>,
    /// Set for a user message that carries pictures.
    pub(crate) parts: Option<Vec<Part>>,
}

impl Owned {
    pub(crate) fn new(role: Role, content: String, reasoning: Option<String>) -> Self {
        Self {
            role,
            content,
            reasoning,
            parts: None,
        }
    }
}

/// Every string of a JSON value (keys too) through [`LiteralMarks::mark`]: a tool's description and parameter schema.
pub(crate) fn mark_json(marks: &LiteralMarks, value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(marks.mark(text).into_owned()),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| mark_json(marks, item)).collect())
        }
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (marks.mark(key).into_owned(), mark_json(marks, item)))
                .collect(),
        ),
        other => other.clone(),
    }
}
