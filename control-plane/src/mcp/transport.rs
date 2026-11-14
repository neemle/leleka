//! The transport seen by a server: one request, notify, alive and close interface that forwards to the stdio or the
//! HTTP implementation. Also the status names of a server as `GET /mcp` prints them.

use super::{Cancel, Duration, McpError, Status, Transport, Value};

impl Transport {
    pub(super) fn alive(&self) -> bool {
        match self {
            Self::Stdio(t) => t.alive(),
            Self::Http(t) => t.alive(),
        }
    }

    pub(super) async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<Cancel>,
    ) -> Result<Value, McpError> {
        match self {
            Self::Stdio(t) => t.request(method, params, timeout, cancel).await,
            Self::Http(t) => t.request(method, params, timeout, cancel).await,
        }
    }

    pub(super) async fn notify(&self, method: &str) -> Result<(), McpError> {
        match self {
            Self::Stdio(t) => t.notify(method, None).await,
            Self::Http(t) => t.notify(method, None).await,
        }
    }

    pub(super) async fn close(&self) {
        match self {
            Self::Stdio(t) => t.close().await,
            Self::Http(t) => t.close().await,
        }
    }
}

impl Status {
    pub(super) fn as_str(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Failed => "failed",
            Self::Stopped => "stopped",
        }
    }
}
