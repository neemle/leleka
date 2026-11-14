//! The default MCP settings (timeouts, result cap, round limit), the message text of each `McpError`, and the
//! reading of a JSON-RPC response as its `result` or the error it carried.

use super::{McpError, Settings, Value, json};

impl Default for Settings {
    fn default() -> Self {
        Self {
            timeout_s: 60.0,
            max_result_chars: 20_000,
            max_rounds: 8,
            start_timeout_s: 120.0,
        }
    }
}

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Failed(m) | Self::Timeout(m) => f.write_str(m),
            Self::Cancelled => f.write_str("stopped"),
        }
    }
}

pub(super) fn failed(message: impl Into<String>) -> McpError {
    McpError::Failed(message.into())
}

/// A response `result`, or the error a JSON-RPC response carried (`_wait` of the Original).
pub(super) fn response_result(message: &Value) -> Result<Value, McpError> {
    if let Some(error) = message.get("error") {
        let (text, code) = match error {
            Value::Object(object) => (
                object
                    .get("message")
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                    .unwrap_or("error")
                    .to_owned(),
                object.get("code").cloned().unwrap_or(Value::Null),
            ),
            other => (other.to_string(), Value::Null),
        };
        let code = if code.is_null() {
            "None".to_owned()
        } else {
            code.to_string()
        };
        return Err(failed(format!("{text} (code {code})")));
    }
    Ok(message
        .get("result")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({})))
}
