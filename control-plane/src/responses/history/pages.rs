//! Paging a stored response's input items: where a page starts and how one stored item is projected for the client.

use super::{StoredResponse, Value, json};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

impl StoredResponse {
    /// The position of the first item of the page: after the cursor `after` in the requested order.
    pub(super) fn page_start(
        &self,
        prefix: &str,
        after: Option<&str>,
        descending: bool,
    ) -> Result<usize, &'static str> {
        let Some(cursor) = after else {
            return Ok(0);
        };
        let index = cursor
            .strip_prefix(prefix)
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|i| *i < self.input_len && format!("{prefix}{i}") == cursor)
            .ok_or("after does not identify an input item of this response")?;
        Ok(if descending {
            self.input_len - index
        } else {
            index + 1
        })
    }

    /// Project rather than mutate the transcript used for prompt replay.
    /// IDs identify occurrences in this response, so repeated client IDs
    /// cannot make a pagination cursor ambiguous. call_id stays intact.
    pub(super) fn projected_item(&self, prefix: &str, index: usize) -> Result<Value, &'static str> {
        let mut item = self.transcript[index].clone();
        item.as_object_mut()
            .ok_or("stored input item is not an object")?
            .insert("id".into(), json!(format!("{prefix}{index}")));
        if item.get("role").is_some() && (item.get("type").is_none() || item["type"] == "message") {
            as_message(&mut item);
        }
        Ok(item)
    }
}

/// A role item as a `message` with typed content parts and a status.
fn as_message(item: &mut Value) {
    item["type"] = json!("message");
    if let Some(text) = item["content"].as_str() {
        item["content"] = if item["role"] == "assistant" {
            json!([{"type":"output_text","text":text,"annotations":[]}])
        } else {
            json!([{"type":"input_text","text":text}])
        };
    }
    let assistant = item["role"] == "assistant";
    if let Some(parts) = item["content"].as_array_mut() {
        for part in parts {
            type_text_part(part, assistant);
        }
    }
    if item.get("status").is_none() {
        item["status"] = json!("completed");
    }
}

/// A text part takes the type of its speaker; an assistant's part carries `annotations`.
fn type_text_part(part: &mut Value, assistant: bool) {
    if part["type"] == "input_text" || part["type"] == "output_text" {
        part["type"] = json!(if assistant {
            "output_text"
        } else {
            "input_text"
        });
        if assistant && part.get("annotations").is_none() {
            part["annotations"] = json!([]);
        }
    }
}
