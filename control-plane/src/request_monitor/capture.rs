//! The request monitor: ring of records, the response tap that fills a record, and capture of a request.

use leleka_obs::time::{Clock as _, SystemClock};
use super::{
    Arc, BODY_LIMIT, Body, Bytes, Context, HeaderValue, IntoResponse, LINE_LIMIT, Mutex, Next, Pin, Poll,
    RESPONSE_LIMIT, RETENTION, Record, Request, RequestMonitor, Response, Shared, State, StatusCode, Stream, Tap,
    Value, VecDeque, clipped, header, json, now_unix,
};

/// The model name the request asks for, `null` when it is absent or not a string.
fn request_model(request: &Value) -> Value {
    request
        .get("model")
        .filter(|m| m.is_string())
        .cloned()
        .unwrap_or(Value::Null)
}

/// The response format type (`response_format.type` or `text.format.type`), `null` when there is none.
fn request_format(request: &Value) -> Value {
    request
        .get("response_format")
        .and_then(|f| f.get("type"))
        .or_else(|| request.pointer("/text/format/type"))
        .cloned()
        .unwrap_or(Value::Null)
}

/// A record for a request that has just been queued: its path, model, stream flag, response format and clipped input.
fn queued_record(path: &str, request: &Value, (input, input_truncated): (String, bool)) -> Record {
    Record {
        id: uuid::Uuid::new_v4().simple().to_string()[..12].to_owned(),
        path: path.to_owned(),
        model: request_model(request),
        started_at: now_unix(),
        state: "queued",
        outcome: None,
        stream: request.get("stream") == Some(&json!(true)),
        response_format: request_format(request),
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
        clock: SystemClock.now(),
    }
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

    pub(super) fn begin(&self, path: &str, body: &[u8]) -> Shared {
        let request: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let raw = if request.is_null() {
            String::from_utf8_lossy(body).into_owned()
        } else {
            serde_json::to_string_pretty(&request).unwrap_or_default()
        };
        let record = Arc::new(Mutex::new(queued_record(path, &request, clipped(&raw))));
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

impl Tap {
    pub(super) fn absorb(&mut self, chunk: &[u8]) {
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

    pub(super) fn settle(&mut self, outcome: Option<&'static str>) {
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

pub(super) fn too_large() -> Response {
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
    let (parts, body) = response.into_parts();
    if let Ok(mut r) = record.lock() {
        r.http_status = Some(parts.status.as_u16());
    }
    if is_event_stream(&parts) {
        return tapped_response(parts, body, record);
    }
    buffered_response(parts, body, record).await
}

/// A streamed response: the body passes through a tap that fills the record as the events go by.
fn tapped_response(parts: axum::http::response::Parts, body: Body, record: Shared) -> Response {
    let tap = Tap {
        inner: body.into_data_stream(),
        record,
        pending: Vec::new(),
        done: false,
    };
    Response::from_parts(parts, Body::from_stream(tap))
}

/// Whether the response is a server-sent event stream.
fn is_event_stream(parts: &axum::http::response::Parts) -> bool {
    parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"))
}

/// A response that is sent whole: read it (up to the limit), record it, and hand it on.
async fn buffered_response(
    mut parts: axum::http::response::Parts,
    body: Body,
    record: Shared,
) -> Response {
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
        Err(error) => unreadable_response(&record, &error),
    }
}

/// The answer when a whole response body could not be read.
fn unreadable_response(record: &Shared, error: &axum::Error) -> Response {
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
