//! Bounded reader for SSE emitted by our own native Responses pipeline.
use axum::body::Body;
use http_body::Body as _;
use serde_json::Value;
use std::{future::poll_fn, pin::Pin};

/// Transport comments keep silent connections active through intermediaries. They carry no model data, usage, sequence
/// number, or completion semantics. A client that counts only events gets those from the Responses stream heartbeat,
/// which the Chat and Messages adapters translate.
pub(crate) fn keep_alive() -> axum::response::sse::KeepAlive {
    axum::response::sse::KeepAlive::new().interval(std::time::Duration::from_secs(15)).text("keep-alive")
}

pub(crate) const MAX_EVENT: usize = 64 * 1024 * 1024;
pub(crate) struct NativeEvents<'a> {
    body: &'a mut Body,
    buffer: Vec<u8>,
}
impl<'a> NativeEvents<'a> {
    pub(crate) fn new(body: &'a mut Body) -> Self {
        Self { body, buffer: Vec::new() }
    }
    pub(crate) async fn next(&mut self) -> Result<Value, &'static str> {
        loop {
            while let Some(end) = self.buffer.windows(2).position(|w| w == b"\n\n") {
                let frame: Vec<_> = self.buffer.drain(..end + 2).collect();
                let text = std::str::from_utf8(&frame).map_err(|_| "native stream is not UTF-8")?;
                if let Some(data) = text.lines().find_map(|line| line.strip_prefix("data: ")) {
                    return serde_json::from_str(data).map_err(|_| "invalid native stream event");
                }
            }
            let frame = poll_fn(|cx| Pin::new(&mut *self.body).poll_frame(cx))
                .await
                .ok_or("native stream ended without a terminal event")?
                .map_err(|_| "native stream read failed")?;
            let Ok(data) = frame.into_data() else {
                continue;
            };
            if data.len() > MAX_EVENT - self.buffer.len() {
                return Err("native stream event exceeds 64 MiB");
            }
            self.buffer.extend_from_slice(&data);
        }
    }
}
