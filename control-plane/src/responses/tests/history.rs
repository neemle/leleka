//! Stored response history: durable round trip, eviction, counting and the bounded store.

use super::super::history::Exchange;
use super::super::*;

/// Open the durable history again after a handle was dropped. `flock` belongs to the open file
/// description; a child another test forks while the handle is open keeps it until exec, so under a
/// parallel run the lock can outlive the `drop` by a few milliseconds. The production rule stays strict.
fn reopen_history(root: &std::path::Path) -> ResponseHistory {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        match ResponseHistory::open(Some(root)) {
            Err(error)
                if error.contains("already in use") && std::time::Instant::now() < deadline =>
            {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            other => return other.unwrap(),
        }
    }
}

#[cfg(unix)]
fn durable_input() -> Value {
    json!([{"role":"user","content":"exact"},
        {"type":"custom_tool_call","call_id":"call_x","namespace":"files","name":"run","input":"a\nb"},
        {"type":"custom_tool_call_output","call_id":"call_x","output":"done"}])
}

/// 65 responses: two more than the store keeps.
#[cfg(unix)]
fn insert_durable_responses(history: &mut ResponseHistory, input: &Value) {
    for i in 0..65 {
        let id = format!("resp_{i}");
        let output = json!([{"type":"message","role":"assistant","content":"A"}]);
        let response = json!({"id":id,"model":"model","object":"response","status":"completed","output":output});
        history.insert(&id, "model", input, &response).unwrap();
    }
}

#[cfg(unix)]
fn assert_evicted_history_survived_the_reopen(
    history: &ResponseHistory,
    input: &Value,
    before: &Value,
) {
    assert_eq!(history.entries.len(), 63);
    assert!(history.get("resp_0", "model").is_none());
    assert!(history.get("resp_1", "model").is_none());
    assert!(history.get("resp_64", "other-model").is_none());
    assert_eq!(&history.entries["resp_64"].response, before);
    assert_eq!(
        &history.entries["resp_64"].transcript[..3],
        input.as_array().unwrap()
    );
}

/// A non-file destination fails closed without mutating memory or committed bytes.
#[cfg(unix)]
fn assert_blocked_commit_fails_closed(
    root: &std::path::Path,
    history: &mut ResponseHistory,
    committed: &[u8],
) {
    std::fs::create_dir(root.join("history-v1.pending")).unwrap();
    assert!(history.delete_committed("resp_64").is_err());
    assert!(history.get("resp_64", "model").is_some());
    assert_eq!(
        std::fs::read(root.join("history-v1.json")).unwrap(),
        committed
    );
    std::fs::remove_dir(root.join("history-v1.pending")).unwrap();
    assert!(history.delete_committed("resp_64").is_err()); // failed store stays fenced
}

#[cfg(unix)]
fn assert_corrupt_snapshots_are_refused(
    root: &std::path::Path,
    snapshot: &std::path::Path,
    committed: &[u8],
) {
    for corruption in [b"{".to_vec(), b"{\"schema\":2,\"entries\":[]}".to_vec()] {
        std::fs::write(snapshot, &corruption).unwrap();
        assert!(ResponseHistory::open(Some(root)).is_err());
        assert_eq!(std::fs::read(snapshot).unwrap(), corruption);
    }
    std::fs::write(snapshot, committed).unwrap();
    let mut forged: Value = serde_json::from_slice(committed).unwrap();
    forged["entries"][0]["input_len"] = json!(999999);
    std::fs::write(snapshot, serde_json::to_vec(&forged).unwrap()).unwrap();
    assert!(ResponseHistory::open(Some(root)).is_err());
}

#[cfg(unix)]
fn assert_loose_permissions_are_refused(
    root: &std::path::Path,
    snapshot: &std::path::Path,
    committed: &[u8],
    before: &Value,
) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(snapshot, committed).unwrap();
    std::fs::set_permissions(snapshot, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(ResponseHistory::open(Some(root)).is_err());
    std::fs::set_permissions(snapshot, std::fs::Permissions::from_mode(0o600)).unwrap();
    let history = reopen_history(root);
    assert_eq!(&history.entries["resp_64"].response, before);
}

#[cfg(unix)]
fn assert_symlinked_root_is_refused(root: &std::path::Path) {
    let link = root.with_extension("symlink");
    std::os::unix::fs::symlink(root, &link).unwrap();
    assert!(ResponseHistory::open(Some(&link)).is_err());
    std::fs::remove_file(link).unwrap();
}

fn assert_damaged_snapshots_are_refused(root: &std::path::Path, snapshot: &std::path::Path) {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(snapshot)
        .unwrap();
    file.set_len(crate::history_store::MAX_SNAPSHOT_BYTES + 1)
        .unwrap();
    drop(file);
    assert!(ResponseHistory::open(Some(root)).is_err());
    std::fs::remove_file(snapshot).unwrap();
    std::os::unix::fs::symlink("missing", snapshot).unwrap();
    assert!(ResponseHistory::open(Some(root)).is_err());
}

/// Interrupted unpublished data is never replayed.
#[cfg(unix)]
fn assert_unpublished_stage_is_dropped(
    root: &std::path::Path,
    snapshot: &std::path::Path,
    committed: &[u8],
    before: &Value,
) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::remove_file(snapshot).unwrap();
    std::fs::write(snapshot, committed).unwrap();
    std::fs::set_permissions(snapshot, std::fs::Permissions::from_mode(0o600)).unwrap();
    let stage = root.join("history-v1.pending");
    std::fs::write(&stage, "incomplete").unwrap();
    std::fs::set_permissions(&stage, std::fs::Permissions::from_mode(0o600)).unwrap();
    let history = ResponseHistory::open(Some(root)).unwrap();
    assert!(!stage.exists());
    assert_eq!(&history.entries["resp_64"].response, before);
}

#[cfg(unix)]
#[test]
fn durable_history_roundtrip_delete_eviction_and_faults() {
    let root = std::env::temp_dir().join(format!(
        "strata-durable-{}-{}",
        std::process::id(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut history = ResponseHistory::open(Some(&root)).unwrap();
    assert!(ResponseHistory::open(Some(&root)).is_err());
    let input = durable_input();
    insert_durable_responses(&mut history, &input);
    let before = history.entries["resp_64"].response.clone();
    assert!(history.delete_committed("resp_1").unwrap());
    drop(history);
    let mut history = reopen_history(&root);
    assert_evicted_history_survived_the_reopen(&history, &input, &before);
    let snapshot = root.join("history-v1.json");
    let committed = std::fs::read(&snapshot).unwrap();
    assert_blocked_commit_fails_closed(&root, &mut history, &committed);
    drop(history);
    assert_corrupt_snapshots_are_refused(&root, &snapshot, &committed);
    assert_loose_permissions_are_refused(&root, &snapshot, &committed, &before);
    assert_symlinked_root_is_refused(&root);
    assert_damaged_snapshots_are_refused(&root, &snapshot);
    assert_unpublished_stage_is_dropped(&root, &snapshot, &committed, &before);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn history_counts_response_and_transcript_and_reclaims_deleted_entries() {
    let mut history = ResponseHistory::default();
    let first = json!({"id":"resp_a","model":"model","output":[],"metadata":{"tag":"kept"}});
    let input = json!("hi");
    history.insert("resp_a", "model", &input, &first).unwrap();
    let expected = serde_json::to_vec(&json!([{"role":"user","content":"hi"}]))
        .unwrap()
        .len()
        + serde_json::to_vec(&first).unwrap().len();
    assert_eq!(history.bytes, expected);
    assert_eq!(history.entries["resp_a"].response, first);
    let second = json!({"id":"resp_b", "model":"model","output":[],"metadata":{"tag":"kept"}});
    let exchange = Exchange {
        id: "resp_b",
        model: "model",
        input: &input,
        response: &second,
    };
    assert!(history.insert_with_limit(exchange, expected - 1).is_err());
    assert!(history.get("resp_a", "model").is_some());
    history.insert_with_limit(exchange, expected).unwrap();
    assert!(history.get("resp_a", "model").is_none());
    assert!(history.remove("resp_b"));
    assert!(!history.remove("resp_b"));
    assert_eq!(history.bytes, 0);
    assert!(history.order.is_empty() && history.entries.is_empty());
    assert!(history.insert("wrong", "model", &input, &first).is_err());
}

#[test]
fn bounded_history_evicts_oldest_response() {
    let mut history = ResponseHistory::default();
    for index in 0..=MAX_STORED_RESPONSES {
        history
            .insert(
                &format!("resp_{index}"),
                "model",
                &json!("hi"),
                &json!({"id":format!("resp_{index}"),"model":"model","output":[]}),
            )
            .unwrap();
    }
    assert_eq!(history.entries.len(), MAX_STORED_RESPONSES);
    assert!(history.get("resp_0", "model").is_none());
    assert!(history.get("resp_1", "other-model").is_none());
    assert!(history.get("resp_1", "model").is_some());
}
