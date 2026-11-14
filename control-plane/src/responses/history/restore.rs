//! Reading the checksummed disk snapshot back: the decode, the per-entry checks and the rebuild.

use super::{Deserialize, MAX_STORED_RESPONSES, ResponseHistory, StoredResponse, Value};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    schema: u32,
    sha256: String,
    entries: Vec<StoredResponse>,
}

/// The entries of a snapshot whose schema, entry count and checksum are right.
pub(super) fn decode_snapshot(bytes: &[u8]) -> Result<Vec<StoredResponse>, &'static str> {
    let snapshot: Snapshot =
        serde_json::from_slice(bytes).map_err(|_| "invalid history snapshot")?;
    if snapshot.schema != 1 || snapshot.entries.len() > MAX_STORED_RESPONSES {
        return Err("unsupported history snapshot schema or entry count");
    }
    use sha2::Digest;
    let encoded = serde_json::to_vec(&snapshot.entries).map_err(|_| "invalid history snapshot")?;
    if hex::encode(sha2::Sha256::digest(&encoded)) != snapshot.sha256 {
        return Err("history snapshot checksum mismatch");
    }
    drop(encoded);
    Ok(snapshot.entries)
}

fn valid_id(id: &str) -> bool {
    id.starts_with("resp_")
        && id.len() <= 180
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn valid_metadata(entry: &StoredResponse, id: &str) -> bool {
    valid_id(id)
        && !entry.model.is_empty()
        && entry.model.len() <= 180
        && entry.input_len <= entry.transcript.len()
        && entry.response["object"] == "response"
        && matches!(
            entry.response["status"].as_str(),
            Some("completed" | "incomplete")
        )
}

/// Check one persisted entry, rebuild it through `insert` and compare, never trusting persisted size or transcript
/// bounds.
pub(super) fn restore_entry(
    history: &mut ResponseHistory,
    entry: StoredResponse,
) -> Result<(), &'static str> {
    let id = entry.response["id"]
        .as_str()
        .ok_or("invalid stored response ID")?;
    if !valid_metadata(&entry, id) {
        return Err("invalid stored response metadata");
    }
    let input = Value::Array(entry.transcript[..entry.input_len].to_vec());
    if !input.as_array().unwrap().iter().all(Value::is_object) {
        return Err("invalid stored response input");
    }
    let count = history.entries.len();
    history.insert(id, &entry.model, &input, &entry.response)?;
    let rebuilt = &history.entries[id];
    if history.entries.len() != count + 1
        || rebuilt.bytes != entry.bytes
        || rebuilt.transcript != entry.transcript
    {
        return Err("inconsistent or oversized history snapshot");
    }
    Ok(())
}
