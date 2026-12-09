//! One message of the request while the prompt is assembled, and the marking of client JSON.

use leleka_gateway_text::prompt::{self, Json, Message, Part, Role};
use leleka_tokenizer::LiteralMarks;
use serde_json::Value;

/// One message of the request while the prompt is assembled.
pub(crate) struct Owned {
    pub(crate) role: Role,
    pub(crate) content: String,
    pub(crate) reasoning: Option<String>,
    /// Set for a user message that carries pictures.
    pub(crate) parts: Option<Vec<Part>>,
    pub(crate) tool_calls: Vec<Json>,
    pub(crate) answered_call: Option<String>,
}

impl Owned {
    pub(crate) fn new(role: Role, content: String, reasoning: Option<String>) -> Self {
        Self {
            role,
            content,
            reasoning,
            parts: None,
            tool_calls: Vec::new(),
            answered_call: None,
        }
    }

    pub(crate) fn tool_result(call_id: String, content: String) -> Self {
        let mut result = Self::new(Role::User, content, None);
        result.answered_call = Some(call_id);
        result
    }

    pub(crate) fn as_message(&self) -> Message<'_> {
        Message {
            role: self.role,
            content: &self.content,
            reasoning: self.reasoning.as_deref(),
            parts: self.parts.as_deref(),
        }
    }

    pub(crate) fn template_json(&self) -> Json {
        match &self.answered_call {
            Some(call_id) => prompt::tool_result_message(call_id, &self.content),
            None => prompt::with_tool_calls(prompt::template_message(&self.as_message()), &self.tool_calls),
        }
    }

    pub(crate) fn image_sources(&self) -> impl Iterator<Item = String> + '_ {
        self.parts.iter().flatten().filter_map(|part| match part {
            Part::Image(source) => Some(source.clone()),
            Part::Text(_) => None,
        })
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
