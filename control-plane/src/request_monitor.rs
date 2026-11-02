//! The API request monitor: `GET /api/requests`, the opt-in inspection of the last requests' prompts and answers of the Python
//! service (`api_monitor` in its config; `engine/strata/serve/server.py` `begin_request` / `request_records`, tests in
//! `serve/test_monitor.py`).
//!
//! It keeps the last [`RETENTION`] requests of the three generation dialects (`/v1/chat/completions`, `/v1/messages`,
//! `/v1/responses`) in memory: the request body as pretty JSON, the generated text and reasoning, the usage, the error, the
//! HTTP status and the wall-clock timings. It is off unless the config sets `"api_monitor": true`, because it holds prompts
//! and answers in memory; nothing is written to disk and request headers (credentials) are never captured. Every captured
//! text is bounded to [`CAP`] bytes and says so (`*_truncated`).
//!
//! The capture is a middleware around the three routes: it reads the request body once (bounded by the 16 MiB route limit),
//! hands the same bytes on, and either collects a JSON response or taps an event stream chunk by chunk without delaying it.
//! A stream whose consumer goes away before it ends is recorded as `disconnected`.
//!
//! Differences from the Python monitor, all deliberate: `/v1/responses` is monitored too; `queue_s` and `load_s` are `null`
//! (a request's wait for the engine is not attributed per request here: see `/metrics` `live.queued`); the state is `queued`
//! until the first generated text, then `generating`, then `completed`, `error` or `disconnected`; there is no HTML page.
use std::{
    collections::VecDeque,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::{HeaderValue, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures_core::Stream;
use serde_json::{Map, Value, json};

/// Requests kept.
pub const RETENTION: usize = 100;
/// Bytes kept of each captured text (the request, the output, the reasoning, the response).
pub const CAP: usize = 262_144;
/// Body limit of the generation routes.
const BODY_LIMIT: usize = 16 * 1024 * 1024;
/// A response collected whole (not an event stream) is read up to this size for capture.
const RESPONSE_LIMIT: usize = 64 * 1024 * 1024;
/// A single event line longer than this is dropped from the capture (the stream itself is untouched).
const LINE_LIMIT: usize = 1 << 20;

#[derive(Debug)]
struct Record {
    id: String,
    path: String,
    model: Value,
    started_at: f64,
    state: &'static str,
    outcome: Option<&'static str>,
    stream: bool,
    response_format: Value,
    input: String,
    input_truncated: bool,
    output: String,
    output_truncated: bool,
    reasoning: String,
    reasoning_truncated: bool,
    first_token_s: Option<f64>,
    usage: Option<Value>,
    error: Option<Value>,
    http_status: Option<u16>,
    response: Option<String>,
    response_truncated: bool,
    wallclock_s: Option<f64>,
    finished_at: Option<f64>,
    clock: Instant,
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn seconds(since: Instant) -> f64 {
    (since.elapsed().as_secs_f64() * 1000.0).round() / 1000.0
}

/// Append `add` to `target` without exceeding [`CAP`] bytes (cut at a character boundary); true when something was left out.
fn append_clipped(target: &mut String, flag: &mut bool, add: &str) {
    let room = CAP.saturating_sub(target.len());
    if add.len() <= room {
        target.push_str(add);
        return;
    }
    let mut end = room;
    while end > 0 && !add.is_char_boundary(end) {
        end -= 1;
    }
    target.push_str(&add[..end]);
    *flag = true;
}

fn clipped(text: &str) -> (String, bool) {
    let mut out = String::new();
    let mut flag = false;
    append_clipped(&mut out, &mut flag, text);
    (out, flag)
}

impl Record {
    fn first_text(&mut self) {
        if self.first_token_s.is_none() {
            self.first_token_s = Some(seconds(self.clock));
            self.state = "generating";
        }
    }

    fn add_output(&mut self, text: Option<&str>) {
        if let Some(text) = text.filter(|t| !t.is_empty()) {
            self.first_text();
            append_clipped(&mut self.output, &mut self.output_truncated, text);
        }
    }

    fn add_reasoning(&mut self, text: Option<&str>) {
        if let Some(text) = text.filter(|t| !t.is_empty()) {
            self.first_text();
            append_clipped(&mut self.reasoning, &mut self.reasoning_truncated, text);
        }
    }

    /// One server-sent event (`data:` payload) of any of the three dialects.
    fn absorb_event(&mut self, event: &Value) {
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
    fn absorb_response(&mut self, body: &Value) {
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

    fn settle(&mut self, outcome: Option<&'static str>) {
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
    fn render(&self, detail: bool) -> Value {
        let mut out = Map::new();
        let mut put = |key: &str, value: Value| {
            out.insert(key.to_owned(), value);
        };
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
}

type Shared = Arc<Mutex<Record>>;

/// The monitor: disabled (nothing is kept) or a bounded list of request records.
#[derive(Default)]
pub struct RequestMonitor {
    enabled: bool,
    records: Mutex<VecDeque<Shared>>,
}

impl RequestMonitor {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            records: Mutex::new(VecDeque::new()),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    fn begin(&self, path: &str, body: &[u8]) -> Shared {
        let request: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let raw = if request.is_null() {
            String::from_utf8_lossy(body).into_owned()
        } else {
            serde_json::to_string_pretty(&request).unwrap_or_default()
        };
        let (input, input_truncated) = clipped(&raw);
        let record = Arc::new(Mutex::new(Record {
            id: uuid::Uuid::new_v4().simple().to_string()[..12].to_owned(),
            path: path.to_owned(),
            model: request
                .get("model")
                .filter(|m| m.is_string())
                .cloned()
                .unwrap_or(Value::Null),
            started_at: now_unix(),
            state: "queued",
            outcome: None,
            stream: request.get("stream") == Some(&json!(true)),
            response_format: request
                .get("response_format")
                .and_then(|f| f.get("type"))
                .or_else(|| request.pointer("/text/format/type"))
                .cloned()
                .unwrap_or(Value::Null),
            input,
            input_truncated,
            output: String::new(),
            output_truncated: false,
            reasoning: String::new(),
            reasoning_truncated: false,
            first_token_s: None,
            usage: None,
            error: None,
            http_status: None,
            response: None,
            response_truncated: false,
            wallclock_s: None,
            finished_at: None,
            clock: Instant::now(),
        }));
        if let Ok(mut records) = self.records.lock() {
            if records.len() == RETENTION {
                records.pop_front();
            }
            records.push_back(record.clone());
        }
        record
    }

    /// Newest first, without prompts and answers.
    pub fn summaries(&self) -> Vec<Value> {
        let records: Vec<Shared> = self
            .records
            .lock()
            .map(|r| r.iter().rev().cloned().collect())
            .unwrap_or_default();
        records
            .iter()
            .filter_map(|record| record.lock().ok().map(|r| r.render(false)))
            .collect()
    }

    /// One whole record, `None` once it was evicted (or never existed).
    pub fn detail(&self, id: &str) -> Option<Value> {
        let record = self
            .records
            .lock()
            .ok()?
            .iter()
            .find(|r| r.lock().is_ok_and(|r| r.id == id))?
            .clone();
        let rendered = record.lock().ok()?.render(true);
        Some(rendered)
    }
}

/// An event stream passed through unchanged while its events are read into the record.
struct Tap {
    inner: axum::body::BodyDataStream,
    record: Shared,
    pending: Vec<u8>,
    done: bool,
}

impl Tap {
    fn absorb(&mut self, chunk: &[u8]) {
        self.pending.extend_from_slice(chunk);
        let Ok(mut record) = self.record.lock() else {
            return;
        };
        while let Some(newline) = self.pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=newline).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim_end_matches(['\r', '\n']).strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" || data.len() > LINE_LIMIT {
                continue;
            }
            if let Ok(event) = serde_json::from_str::<Value>(data) {
                record.absorb_event(&event);
            }
        }
        if self.pending.len() > LINE_LIMIT {
            self.pending.clear();
        }
    }

    fn settle(&mut self, outcome: Option<&'static str>) {
        self.done = true;
        if let Ok(mut record) = self.record.lock() {
            record.settle(outcome);
        }
    }
}

impl Stream for Tap {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                self.absorb(&chunk);
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(error))) => {
                self.settle(Some("disconnected"));
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                self.settle(None);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for Tap {
    fn drop(&mut self) {
        if !self.done {
            // the consumer went away before the stream ended
            self.settle(Some("disconnected"));
        }
    }
}

fn too_large() -> Response {
    let body =
        json!({"error": {"message": "request body too large", "type": "invalid_request_error"}});
    (StatusCode::PAYLOAD_TOO_LARGE, axum::Json(body)).into_response()
}

/// Middleware for the generation routes: record the request and its answer when the monitor is on; a no-op otherwise.
pub async fn capture(
    State(monitor): State<Arc<RequestMonitor>>,
    request: Request,
    next: Next,
) -> Response {
    if !monitor.enabled {
        return next.run(request).await;
    }
    let path = request.uri().path().to_owned();
    let (parts, body) = request.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, BODY_LIMIT).await else {
        return too_large();
    };
    let record = monitor.begin(&path, &bytes);
    let response = next
        .run(Request::from_parts(parts, Body::from(bytes)))
        .await;
    let (mut parts, body) = response.into_parts();
    if let Ok(mut r) = record.lock() {
        r.http_status = Some(parts.status.as_u16());
    }
    let streaming = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    if streaming {
        let tap = Tap {
            inner: body.into_data_stream(),
            record,
            pending: Vec::new(),
            done: false,
        };
        return Response::from_parts(parts, Body::from_stream(tap));
    }
    match axum::body::to_bytes(body, RESPONSE_LIMIT).await {
        Ok(bytes) => {
            if let Ok(mut r) = record.lock() {
                if let Ok(value) = serde_json::from_slice::<Value>(&bytes) {
                    r.absorb_response(&value);
                }
                r.settle(None);
            }
            if let Ok(length) = HeaderValue::from_str(&bytes.len().to_string()) {
                parts.headers.insert(header::CONTENT_LENGTH, length);
            }
            Response::from_parts(parts, Body::from(bytes))
        }
        Err(error) => {
            if let Ok(mut r) = record.lock() {
                r.settle(Some("disconnected"));
            }
            crate::elog!("request monitor: could not read a response body: {error}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "response body unavailable",
            )
                .into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Shared {
        RequestMonitor::new(true).begin(
            "/v1/chat/completions",
            br#"{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
    }

    #[test]
    fn the_request_is_captured_as_pretty_json_with_its_model_and_stream_flag() {
        let monitor = RequestMonitor::new(true);
        let shared = monitor.begin("/v1/responses", br#"{"model":"qwen","stream":false,"text":{"format":{"type":"json_object"}},"input":"hi"}"#);
        let r = shared.lock().unwrap();
        assert_eq!(
            (r.model.clone(), r.stream, r.state),
            (json!("qwen"), false, "queued")
        );
        assert_eq!(r.response_format, json!("json_object"));
        assert!(r.input.contains("\"input\": \"hi\""), "{}", r.input);
        assert_eq!(r.id.len(), 12);
        // a body that is not JSON is kept as text
        let other = monitor.begin("/v1/responses", b"not json");
        assert_eq!(other.lock().unwrap().input, "not json");
    }

    #[test]
    fn chat_anthropic_and_responses_streams_are_read() {
        let shared = record();
        let mut r = shared.lock().unwrap();
        r.absorb_event(&json!({"choices": [{"delta": {"content": "Hel"}}]}));
        assert_eq!(r.state, "generating");
        assert!(r.first_token_s.is_some());
        r.absorb_event(&json!({"choices": [{"delta": {"content": "lo", "reasoning_content": "think"}}], "usage": {"completion_tokens": 2}}));
        r.absorb_event(
            &json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "!"}}),
        );
        r.absorb_event(&json!({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "+"}}));
        r.absorb_event(&json!({"type": "response.output_text.delta", "delta": "?"}));
        r.absorb_event(&json!({"type": "response.reasoning_text.delta", "delta": "-"}));
        assert_eq!(
            (r.output.as_str(), r.reasoning.as_str()),
            ("Hello!?", "think+-")
        );
        assert_eq!(r.usage, Some(json!({"completion_tokens": 2})));
        r.absorb_event(&json!({"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 1}}}));
        r.absorb_event(&json!({"type": "message_delta", "usage": {"output_tokens": 7}}));
        assert_eq!(
            r.usage,
            Some(json!({"input_tokens": 9, "output_tokens": 7}))
        );
        r.absorb_event(&json!({"type": "response.completed", "response": {"usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}}}));
        assert_eq!(r.usage.as_ref().unwrap()["total_tokens"], 7);
        r.absorb_event(
            &json!({"type": "response.failed", "response": {"error": {"message": "boom"}}}),
        );
        assert_eq!(r.error, Some(json!({"message": "boom"})));
        r.settle(None);
        assert_eq!(r.state, "error");
    }

    #[test]
    fn whole_responses_of_the_three_dialects_are_read() {
        let chat = json!({"choices": [{"message": {"content": "A", "reasoning_content": "r"}}], "usage": {"completion_tokens": 1}});
        let messages = json!({"type": "message", "content": [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": "B"}], "usage": {"output_tokens": 1}});
        let responses = json!({"object": "response", "output": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "x"}], "summary": [{"text": "y"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "C"}]}], "usage": {"output_tokens": 3}});
        for (body, output, reasoning) in [
            (chat, "A", "r"),
            (messages, "B", "t"),
            (responses, "C", "xy"),
        ] {
            let shared = record();
            let mut r = shared.lock().unwrap();
            r.absorb_response(&body);
            r.settle(None);
            assert_eq!(
                (r.output.as_str(), r.reasoning.as_str(), r.state),
                (output, reasoning, "completed")
            );
            assert_eq!(
                serde_json::from_str::<Value>(r.response.as_ref().unwrap()).unwrap(),
                body
            );
            assert!(r.usage.is_some());
        }
    }

    #[test]
    fn an_http_error_or_a_dropped_stream_is_not_a_success() {
        let shared = record();
        let mut r = shared.lock().unwrap();
        r.http_status = Some(429);
        r.settle(None);
        assert_eq!(r.state, "error");
        let shared = record();
        let mut r = shared.lock().unwrap();
        r.http_status = Some(200);
        r.settle(Some("disconnected"));
        assert_eq!((r.state, r.outcome), ("disconnected", Some("disconnected")));
        // settling twice keeps the first verdict
        r.settle(None);
        assert_eq!(r.state, "disconnected");
    }

    #[test]
    fn captured_text_is_bounded_and_flagged_at_a_character_boundary() {
        let shared = record();
        let mut r = shared.lock().unwrap();
        let big = "é".repeat(CAP);
        r.add_output(Some(&big));
        r.add_output(Some("more"));
        assert!(r.output.len() <= CAP && r.output_truncated);
        assert!(r.output.chars().all(|c| c == 'é'));
        let monitor = RequestMonitor::new(true);
        let body = format!("{{\"input\":\"{}\"}}", "x".repeat(CAP + 100));
        let huge = monitor.begin("/v1/responses", body.as_bytes());
        let huge = huge.lock().unwrap();
        assert_eq!(huge.input.len(), CAP);
        assert!(huge.input_truncated);
    }

    #[test]
    fn retention_evicts_the_oldest_and_summaries_leave_the_payload_out() {
        let monitor = RequestMonitor::new(true);
        let first = monitor.begin("/v1/messages", br#"{"messages":[]}"#);
        let first_id = first.lock().unwrap().id.clone();
        for _ in 0..RETENTION {
            monitor.begin("/v1/messages", br#"{"messages":[]}"#);
        }
        assert_eq!(monitor.summaries().len(), RETENTION);
        assert!(monitor.detail(&first_id).is_none());
        let newest = monitor.summaries().remove(0);
        for payload in ["input", "output", "reasoning", "response"] {
            assert!(newest.get(payload).is_none(), "{payload}");
        }
        let detail = monitor.detail(newest["id"].as_str().unwrap()).unwrap();
        assert!(detail.get("input").is_some() && detail.get("output").is_some());
        assert!(newest["queue_s"].is_null() && newest["load_s"].is_null());
    }

    #[test]
    fn a_disabled_monitor_keeps_nothing() {
        let monitor = RequestMonitor::default();
        assert!(!monitor.enabled());
        assert!(monitor.summaries().is_empty());
    }
}
