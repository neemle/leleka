//! The Streamable HTTP transport to an MCP server reached by `url`: each JSON-RPC request is a POST with the
//! configured headers and the session id the server assigned, and the answer is read from a JSON body or from an
//! event stream. It also tracks a broken connection and sends the cancel notification of an abandoned call.

use super::{
    AtomicU64, Cancel, Duration, Http, Map, McpError, Mutex, Ordering, Value, cancelled, failed, fmt_g, json,
    response_result,
};

impl Http {
    pub(super) fn new(config: &Map<String, Value>) -> Self {
        let url = config
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let headers = config
            .get("headers")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.as_str().map_or_else(|| v.to_string(), str::to_owned),
                )
            })
            .collect();
        Self {
            url,
            headers,
            client: reqwest::Client::new(),
            session: Mutex::new(None),
            protocol: Mutex::new(None),
            next_id: AtomicU64::new(0),
            broken: Mutex::new(None),
        }
    }

    pub(super) fn alive(&self) -> bool {
        self.broken.lock().expect("mcp http").is_none()
    }

    pub(super) fn builder(
        &self,
        method: reqwest::Method,
        timeout: Duration,
    ) -> reqwest::RequestBuilder {
        let mut builder = self
            .client
            .request(method, &self.url)
            .timeout(timeout)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .header("User-Agent", "strata");
        for (key, value) in &self.headers {
            builder = builder.header(key.as_str(), value.as_str());
        }
        if let Some(session) = self.session.lock().expect("mcp http").clone() {
            builder = builder.header("Mcp-Session-Id", session);
        }
        if let Some(protocol) = self.protocol.lock().expect("mcp http").clone() {
            builder = builder.header("MCP-Protocol-Version", protocol);
        }
        builder
    }

    /// POST one message; for a request (`id` set) return the response that answers it.
    pub(super) async fn post(
        &self,
        message: &Value,
        id: Option<u64>,
        timeout: Duration,
    ) -> Result<Option<Value>, McpError> {
        let response = self
            .builder(reqwest::Method::POST, timeout)
            .body(serde_json::to_vec(message).expect("json"))
            .send()
            .await
            .map_err(|error| self.unreachable(error))?;
        self.remember_session(&response);
        if !response.status().is_success() {
            return Err(self.rejection(response).await);
        }
        let Some(id) = id else { return Ok(None) }; // a notification: 202, nothing to read
        let found = self.find_response(response, id).await;
        found?
            .map(Some)
            .ok_or_else(|| failed("the server's answer did not contain a response"))
    }

    fn unreachable(&self, error: impl std::fmt::Display) -> McpError {
        failed(format!("could not reach {}: {error}", self.url))
    }

    /// Keep the session id the server hands out.
    fn remember_session(&self, response: &reqwest::Response) {
        if let Some(session) = response
            .headers()
            .get("Mcp-Session-Id")
            .and_then(|v| v.to_str().ok())
        {
            *self.session.lock().expect("mcp http") = Some(session.to_owned());
        }
    }

    /// The error for a response that is not a success.
    async fn rejection(&self, response: reqwest::Response) -> McpError {
        let status = response.status();
        let had_session = self.session.lock().expect("mcp http").is_some();
        let detail: String = response
            .text()
            .await
            .unwrap_or_default()
            .chars()
            .take(300)
            .collect();
        if status.as_u16() == 404 && had_session {
            // The session expired: a restart starts a new one.
            *self.broken.lock().expect("mcp http") = Some(failed("the server ended the session"));
        }
        failed(format!(
            "HTTP {} {}{}",
            status.as_u16(),
            status.canonical_reason().unwrap_or(""),
            if detail.is_empty() {
                String::new()
            } else {
                format!(": {detail}")
            }
        ))
    }

    /// The message that answers request `id`, from an event stream or a JSON body.
    async fn find_response(
        &self,
        response: reqwest::Response,
        id: u64,
    ) -> Result<Option<Value>, McpError> {
        let is_events = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|t| t.contains("text/event-stream"));
        if is_events {
            return Ok(read_events(response, id).await);
        }
        let body = response
            .text()
            .await
            .map_err(|error| self.unreachable(error))?;
        if body.trim().is_empty() {
            return Ok(None);
        }
        let parsed: Value = serde_json::from_str(&body).map_err(|error| self.unreachable(error))?;
        let batch = match parsed {
            Value::Array(items) => items,
            other => vec![other],
        };
        Ok(batch
            .into_iter()
            .find(|m| m.get("id").and_then(Value::as_u64) == Some(id) && m.get("method").is_none()))
    }

    pub(super) async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        mut cancel: Option<Cancel>,
    ) -> Result<Value, McpError> {
        if let Some(error) = self.broken.lock().expect("mcp http").clone() {
            return Err(error);
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let outcome = tokio::select! {
            answer = self.post(&message, Some(id), timeout + Duration::from_secs(5)) => {
                return match answer {
                    Ok(Some(message)) => response_result(&message),
                    Ok(None) => Err(failed("the server's answer did not contain a response")),
                    Err(error) => Err(error),
                };
            }
            () = tokio::time::sleep(timeout) => timeout_error(method, timeout),
            () = cancelled(&mut cancel) => McpError::Cancelled,
        };
        self.notify_cancelled(id, &outcome).await;
        Err(outcome)
    }

    /// Tell the server that request `id` was given up, and why; a failure to tell is ignored.
    async fn notify_cancelled(&self, id: u64, outcome: &McpError) {
        let _ = self
            .notify(
                "notifications/cancelled",
                Some(json!({"requestId": id, "reason": outcome.to_string()})),
            )
            .await;
    }

    pub(super) async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        let mut message = json!({"jsonrpc": "2.0", "method": method});
        if let Some(params) = params {
            message["params"] = params;
        }
        self.post(&message, None, Duration::from_secs(10))
            .await
            .map(|_| ())
    }

    pub(super) async fn close(&self) {
        let Some(_) = self.session.lock().expect("mcp http").clone() else {
            return;
        };
        // End the session on the server (it may not allow that).
        let _ = self
            .builder(reqwest::Method::DELETE, Duration::from_secs(3))
            .send()
            .await;
    }
}

/// The error of a request that got no answer within `timeout`.
pub(super) fn timeout_error(method: &str, timeout: Duration) -> McpError {
    McpError::Timeout(format!(
        "{method} timed out after {} s",
        fmt_g(timeout.as_secs_f64())
    ))
}

/// The response to request `id` among the `data:` lines of one server-sent event, if the event holds it.
fn response_in_event(data: &[String], id: u64) -> Option<Value> {
    let parsed = serde_json::from_str::<Value>(&data.join("\n")).ok();
    let batch = match parsed {
        Some(Value::Array(items)) => items,
        Some(other) => vec![other],
        None => Vec::new(),
    };
    batch
        .into_iter()
        .find(|m| m.get("id").and_then(Value::as_u64) == Some(id) && m.get("method").is_none())
}

/// Read an event stream until the event that answers `id` (it may carry notifications first).
pub(super) async fn read_events(mut response: reqwest::Response, id: u64) -> Option<Value> {
    let mut buffer = Vec::<u8>::new();
    let mut data: Vec<String> = Vec::new();
    loop {
        let chunk = response.chunk().await.ok().flatten();
        let finished = chunk.is_none();
        if let Some(chunk) = chunk {
            buffer.extend_from_slice(&chunk);
        }
        while let Some(newline) = buffer.iter().position(|b| *b == b'\n') {
            let raw: Vec<u8> = buffer.drain(..=newline).collect();
            let line = String::from_utf8_lossy(&raw)
                .trim_end_matches(['\r', '\n'])
                .to_owned();
            if let Some(rest) = line.strip_prefix("data:") {
                data.push(rest.trim_start_matches(' ').to_owned());
            } else if line.is_empty() && !data.is_empty() {
                let found = response_in_event(&data, id);
                data.clear();
                if found.is_some() {
                    return found;
                }
            }
        }
        if finished {
            return None;
        }
    }
}
