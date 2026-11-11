//! Disconnect cancellation and the unload outcome.

use crate::harness::{Behavior, Fixture, credential_child};
use futures_util::StreamExt;
use serde_json::json;
use std::sync::atomic::Ordering;
use std::time::Duration;

#[tokio::test]
async fn daemon_http_disconnect_cancels_one_runtime_generation() {
    if credential_child("lifecycle::daemon_http_disconnect_cancels_one_runtime_generation") {
        return;
    }
    let f = Fixture::new(&[Behavior::WaitForCancel]).await;
    f.native("native0").await;
    let mut body = f.response(true).await.bytes_stream();
    let end = tokio::time::Instant::now() + Duration::from_secs(2);
    let mut received = Vec::new();
    let marker = b"response.output_text.delta";
    while !received.windows(marker.len()).any(|bytes| bytes == marker) {
        received.extend_from_slice(&body.next().await.unwrap().unwrap());
        assert!(tokio::time::Instant::now() < end);
    }
    drop(body);
    while !f.facts[0].cancelled.load(Ordering::SeqCst) {
        assert!(
            tokio::time::Instant::now() < end,
            "disconnect failed to cancel backend"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert_eq!(f.facts[0].starts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn completed_unload_duplicate_returns_retained_outcome_without_reexecution() {
    if credential_child(
        "lifecycle::completed_unload_duplicate_returns_retained_outcome_without_reexecution",
    ) {
        return;
    }
    let f = Fixture::new(&[Behavior::Complete]).await;
    let loaded = f.native("native0").await;
    let command = json!({
        "model": "native0",
        "operation_id": uuid::Uuid::new_v4().to_string(),
        "epoch": loaded["epoch"],
        "handle": "literal-native-handle",
    });
    assert_eq!(f.post("/runtime/unload", command.clone()).await.0, 200);
    assert_eq!(f.outcome(&command).await["state"], 2);
    assert_eq!(f.get("/v1/models", true).await.1["data"], json!([]));
    let (status, value) = f.post("/runtime/unload", command).await;
    assert_eq!(
        status, 200,
        "completed operation UUID must retain its outcome after unload"
    );
    assert_eq!(value["state"], 2);
    assert_eq!(f.facts[0].unloads.load(Ordering::SeqCst), 1);
}
