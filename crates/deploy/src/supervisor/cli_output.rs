//! Parsers of what `leleka-cli` and the gateway print (runtime status, operation records, log tails, token rule).

#[allow(unused_imports)]
use super::*;

/// `model_ready` of the runtime `id` in `leleka-cli status` output; `connected` is the second value.
pub fn parse_runtime_status(text: &str, id: &str) -> Option<(bool, bool)> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let runtime = value
        .get("runtimes")?
        .as_array()?
        .iter()
        .find(|r| r.get("id").and_then(|v| v.as_str()) == Some(id))?;
    Some((
        runtime
            .get("connected")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        runtime
            .get("model_ready")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
    ))
}

/// The operation id and epoch that `leleka-cli load-mtp` prints before it sends the command.
pub fn parse_operation(text: &str) -> Option<(String, String)> {
    text.lines().find_map(|line| {
        let value: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
        Some((
            value.get("operation_id")?.as_str()?.to_owned(),
            value.get("epoch")?.as_str()?.to_owned(),
        ))
    })
}

/// `state` of the pretty JSON that `leleka-cli operation` prints (the numeric `OperationResult.State`).
pub fn parse_operation_state(text: &str) -> Option<i64> {
    let value: serde_json::Value = serde_json::from_str(text.trim()).ok()?;
    value.get("state")?.as_i64()
}

/// The last `lines` lines of a text file (empty when it cannot be read; only the last 256 KiB are looked at).
pub fn tail_of(path: &Path, lines: usize) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = File::open(path) else {
        return String::new();
    };
    let len = file.metadata().map_or(0, |m| m.len());
    let from = len.saturating_sub(256 << 10);
    let mut bytes = Vec::new();
    if file.seek(SeekFrom::Start(from)).is_err() || file.read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..]
        .iter()
        .map(|l| l.chars().take(240).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Token rule of the runtime: 32..4096 printable ASCII bytes.
pub fn valid_token(token: &str) -> bool {
    (32..=4096).contains(&token.len()) && token.bytes().all(|b| (0x21..=0x7e).contains(&b))
}
