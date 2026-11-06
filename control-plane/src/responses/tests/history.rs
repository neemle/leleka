//! Stored response history: durable round trip, eviction, counting and the bounded store.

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
#[test]
fn durable_history_roundtrip_delete_eviction_and_faults() {
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!(
        "strata-durable-{}-{}",
        std::process::id(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut history = ResponseHistory::open(Some(&root)).unwrap();
    assert!(ResponseHistory::open(Some(&root)).is_err());
    let input = json!([{"role":"user","content":"exact"},
        {"type":"custom_tool_call","call_id":"call_x","namespace":"files","name":"run","input":"a\nb"},
        {"type":"custom_tool_call_output","call_id":"call_x","output":"done"}]);
    for i in 0..65 {
        let id = format!("resp_{i}");
        history.insert(&id, "model", &input, &json!({"id":id,"model":"model",
            "object":"response","status":"completed","output":[{"type":"message","role":"assistant","content":"A"}]})).unwrap();
    }
    let before = history.entries["resp_64"].response.clone();
    assert!(history.delete_committed("resp_1").unwrap());
    drop(history);
    let mut history = reopen_history(&root);
    assert_eq!(history.entries.len(), 63);
    assert!(history.get("resp_0", "model").is_none());
    assert!(history.get("resp_1", "model").is_none());
    assert!(history.get("resp_64", "other-model").is_none());
    assert_eq!(history.entries["resp_64"].response, before);
    assert_eq!(
        &history.entries["resp_64"].transcript[..3],
        input.as_array().unwrap()
    );
    let committed = std::fs::read(root.join("history-v1.json")).unwrap();
    // A non-file destination fails closed without mutating memory or committed bytes.
    std::fs::create_dir(root.join("history-v1.pending")).unwrap();
    assert!(history.delete_committed("resp_64").is_err());
    assert!(history.get("resp_64", "model").is_some());
    assert_eq!(
        std::fs::read(root.join("history-v1.json")).unwrap(),
        committed
    );
    std::fs::remove_dir(root.join("history-v1.pending")).unwrap();
    assert!(history.delete_committed("resp_64").is_err()); // failed store stays fenced
    drop(history);
    let snapshot = root.join("history-v1.json");
    for corruption in [b"{".to_vec(), b"{\"schema\":2,\"entries\":[]}".to_vec()] {
        std::fs::write(&snapshot, &corruption).unwrap();
        assert!(ResponseHistory::open(Some(&root)).is_err());
        assert_eq!(std::fs::read(&snapshot).unwrap(), corruption);
    }
    std::fs::write(&snapshot, &committed).unwrap();
    let mut forged: Value = serde_json::from_slice(&committed).unwrap();
    forged["entries"][0]["input_len"] = json!(999999);
    std::fs::write(&snapshot, serde_json::to_vec(&forged).unwrap()).unwrap();
    assert!(ResponseHistory::open(Some(&root)).is_err());
    std::fs::write(&snapshot, &committed).unwrap();
    std::fs::set_permissions(&snapshot, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(ResponseHistory::open(Some(&root)).is_err());
    std::fs::set_permissions(&snapshot, std::fs::Permissions::from_mode(0o600)).unwrap();
    let history = reopen_history(&root);
    assert_eq!(history.entries["resp_64"].response, before);
    drop(history);
    let link = root.with_extension("symlink");
    std::os::unix::fs::symlink(&root, &link).unwrap();
    assert!(ResponseHistory::open(Some(&link)).is_err());
    std::fs::remove_file(link).unwrap();
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&snapshot)
        .unwrap();
    file.set_len(crate::history_store::MAX_SNAPSHOT_BYTES + 1)
        .unwrap();
    drop(file);
    assert!(ResponseHistory::open(Some(&root)).is_err());
    std::fs::remove_file(&snapshot).unwrap();
    std::os::unix::fs::symlink("missing", &snapshot).unwrap();
    assert!(ResponseHistory::open(Some(&root)).is_err());
    std::fs::remove_file(&snapshot).unwrap();
    std::fs::write(&snapshot, &committed).unwrap();
    std::fs::set_permissions(&snapshot, std::fs::Permissions::from_mode(0o600)).unwrap();
    // Interrupted unpublished data is never replayed.
    let stage = root.join("history-v1.pending");
    std::fs::write(&stage, "incomplete").unwrap();
    std::fs::set_permissions(&stage, std::fs::Permissions::from_mode(0o600)).unwrap();
    let history = ResponseHistory::open(Some(&root)).unwrap();
    assert!(!stage.exists());
    assert_eq!(history.entries["resp_64"].response, before);
    drop(history);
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
    assert!(
        history
            .insert_with_limit("resp_b", "model", &input, &second, expected - 1)
            .is_err()
    );
    assert!(history.get("resp_a", "model").is_some());
    history
        .insert_with_limit("resp_b", "model", &input, &second, expected)
        .unwrap();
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
