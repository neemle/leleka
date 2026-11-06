//! The per-request record of the monitor: first token time, output and reasoning text (clipped), usage.

#[allow(unused_imports)]
use super::*;

impl Record {
    pub(super) fn first_text(&mut self) {
        if self.first_token_s.is_none() {
            self.first_token_s = Some(seconds(self.clock));
            self.state = "generating";
        }
    }

    pub(super) fn add_output(&mut self, text: Option<&str>) {
        if let Some(text) = text.filter(|t| !t.is_empty()) {
            self.first_text();
            append_clipped(&mut self.output, &mut self.output_truncated, text);
        }
    }

    pub(super) fn add_reasoning(&mut self, text: Option<&str>) {
        if let Some(text) = text.filter(|t| !t.is_empty()) {
            self.first_text();
            append_clipped(&mut self.reasoning, &mut self.reasoning_truncated, text);
        }
    }

    /// One server-sent event (`data:` payload) of any of the three dialects.
    pub(super) fn absorb_event(&mut self, event: &Value) {
        if let Some(choices) = event.get("choices").and_then(Value::as_array) {
            if let Some(delta) = choices.first().and_then(|choice| choice.get("delta")) {
                self.add_output(delta.get("content").and_then(Value::as_str));
                self.add_reasoning(
                    delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str),
                );
            }
            if let Some(usage) = event.get("usage").filter(|u| u.is_object()) {
                self.usage = Some(usage.clone());
            }
            return;
        }
        match event.get("type").and_then(Value::as_str) {
            Some("content_block_delta") => {
                let delta = &event["delta"];
                self.add_output(delta.get("text").and_then(Value::as_str));
                self.add_reasoning(delta.get("thinking").and_then(Value::as_str));
            }
            Some("message_start") => {
                if let Some(usage) = event.pointer("/message/usage").filter(|u| u.is_object()) {
                    self.usage = Some(usage.clone());
                }
            }
            Some("message_delta") => {
                if let Some(update) = event.get("usage").and_then(Value::as_object) {
                    let mut merged = self
                        .usage
                        .as_ref()
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    merged.extend(update.clone());
                    self.usage = Some(Value::Object(merged));
                }
            }
            Some("response.output_text.delta") => {
                self.add_output(event.get("delta").and_then(Value::as_str))
            }
            Some("response.reasoning_text.delta" | "response.reasoning_summary_text.delta") => {
                self.add_reasoning(event.get("delta").and_then(Value::as_str));
            }
            Some("response.completed" | "response.incomplete") => {
                if let Some(usage) = event.pointer("/response/usage").filter(|u| u.is_object()) {
                    self.usage = Some(usage.clone());
                }
            }
            Some("response.failed") => {
                self.error = Some(
                    event
                        .pointer("/response/error")
                        .cloned()
                        .unwrap_or_else(|| event.clone()),
                );
            }
            Some("error") => {
                self.error = Some(event.get("error").cloned().unwrap_or_else(|| event.clone()))
            }
            _ => {}
        }
    }

    /// A response that was sent whole (any dialect).
    pub(super) fn absorb_response(&mut self, body: &Value) {
        if let Some(error) = body.get("error").filter(|e| !e.is_null()) {
            self.error = Some(error.clone());
        }
        if let Some(usage) = body.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(usage.clone());
        }
        // Chat Completions
        if let Some(message) = body.pointer("/choices/0/message") {
            self.add_output(message.get("content").and_then(Value::as_str));
            self.add_reasoning(
                message
                    .get("reasoning_content")
                    .or_else(|| message.get("reasoning"))
                    .and_then(Value::as_str),
            );
        }
        // Messages
        if let Some(blocks) = body.get("content").and_then(Value::as_array) {
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => self.add_output(block.get("text").and_then(Value::as_str)),
                    Some("thinking") => {
                        self.add_reasoning(block.get("thinking").and_then(Value::as_str))
                    }
                    _ => {}
                }
            }
        }
        // Responses
        if let Some(items) = body.get("output").and_then(Value::as_array) {
            for item in items {
                let parts = item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten();
                match item.get("type").and_then(Value::as_str) {
                    Some("message") => {
                        for part in parts {
                            if part.get("type").and_then(Value::as_str) == Some("output_text") {
                                self.add_output(part.get("text").and_then(Value::as_str));
                            }
                        }
                    }
                    Some("reasoning") => {
                        for part in parts.chain(
                            item.get("summary")
                                .and_then(Value::as_array)
                                .into_iter()
                                .flatten(),
                        ) {
                            self.add_reasoning(part.get("text").and_then(Value::as_str));
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Ok(pretty) = serde_json::to_string_pretty(body) {
            let (text, truncated) = clipped(&pretty);
            self.response = Some(text);
            self.response_truncated = truncated;
        }
    }

    pub(super) fn settle(&mut self, outcome: Option<&'static str>) {
        if self.finished_at.is_some() {
            return;
        }
        self.wallclock_s = Some(seconds(self.clock));
        self.finished_at = Some(now_unix());
        if let Some(outcome) = outcome {
            self.outcome = Some(outcome);
        }
        let failed = self.error.is_some() || self.http_status.is_some_and(|status| status >= 400);
        self.state = if failed {
            "error"
        } else if self.outcome == Some("disconnected") {
            "disconnected"
        } else {
            "completed"
        };
    }

    /// The summary row (no prompts or answers) or the whole record.
    pub(super) fn render(&self, detail: bool) -> Value {
        let mut out = Map::new();
        let mut put = |key: &str, value: Value| {
            out.insert(key.to_owned(), value);
        };
        self.put_summary(&mut put);
        self.put_outcome(&mut put);
        if detail {
            put("input", json!(self.input));
            put("output", json!(self.output));
            put("reasoning", json!(self.reasoning));
            if let Some(response) = &self.response {
                put("response", json!(response));
            }
        }
        Value::Object(out)
    }

    /// The members every rendering has: identity, request shape, truncation flags and timings.
    fn put_summary(&self, put: &mut impl FnMut(&str, Value)) {
        put("id", json!(self.id));
        put("path", json!(self.path));
        put("model", self.model.clone());
        put("started_at", json!(self.started_at));
        put("state", json!(self.state));
        put("stream", json!(self.stream));
        put("response_format", self.response_format.clone());
        put("input_truncated", json!(self.input_truncated));
        put("output_truncated", json!(self.output_truncated));
        put("reasoning_truncated", json!(self.reasoning_truncated));
        put("queue_s", Value::Null);
        put("load_s", Value::Null);
        put("first_token_s", json!(self.first_token_s));
        put(
            "wallclock_s",
            json!(self.wallclock_s.unwrap_or_else(|| seconds(self.clock))),
        );
    }

    /// The members that exist once known: status, finish time, outcome, usage, error.
    fn put_outcome(&self, put: &mut impl FnMut(&str, Value)) {
        if let Some(status) = self.http_status {
            put("http_status", json!(status));
        }
        if let Some(at) = self.finished_at {
            put("finished_at", json!(at));
        }
        if let Some(outcome) = self.outcome {
            put("outcome", json!(outcome));
        }
        if let Some(usage) = &self.usage {
            put("usage", usage.clone());
        }
        if let Some(error) = &self.error {
            put("error", error.clone());
        }
        if self.response.is_some() {
            put("response_truncated", json!(self.response_truncated));
        }
    }
}
