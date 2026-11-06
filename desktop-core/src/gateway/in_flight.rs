//! The in-flight guard of a gateway request (quarantine on drop) and the terminal state of a stream.

#[allow(unused_imports)]
use super::*;

impl Drop for InFlight {
    fn drop(&mut self) {
        // Client disconnect does not prove upstream stopped computing. Quarantine before releasing.
        if !self.complete {
            let _ = self.g.0.pool.set_ready(self.worker, false);
        }
        self.lease.take();
    }
}
impl Terminal {
    pub(super) fn feed(&mut self, bytes: &[u8]) {
        for b in bytes {
            if *b == b'\n' {
                let line = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
                if line.is_empty() {
                    if !self.overflow
                        && let Ok(v) = serde_json::from_slice::<Value>(&self.data)
                        && matches!(
                            v.get("type").and_then(Value::as_str),
                            Some("response.completed" | "response.failed" | "response.incomplete")
                        )
                    {
                        self.complete = true;
                        self.response_id = v
                            .pointer("/response/id")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                    }
                    self.data.clear();
                    self.overflow = false;
                } else if !self.overflow
                    && let Some(data) = line.strip_prefix(b"data:")
                {
                    if self.data.len() + data.len() + 1 > 1024 * 1024 {
                        self.overflow = true;
                    } else {
                        self.data.extend_from_slice(data);
                        self.data.push(b'\n');
                    }
                }
                self.line.clear();
            } else if self.line.len() < 1024 * 1024 {
                self.line.push(*b);
            } else {
                self.overflow = true;
            }
        }
    }
}
