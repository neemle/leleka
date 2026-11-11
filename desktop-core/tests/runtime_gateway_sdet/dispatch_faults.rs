//! Dispatch faults: retry of proven non-acceptance, uncertain dispatch, accepted faults and lost acknowledgement.

use crate::harness::{Behavior, Fixture, PRIVATE_ERROR, credential_child, decode, sse};
use serde_json::json;
use std::sync::atomic::Ordering;
use std::time::Duration;

#[tokio::test]
async fn proven_nonacceptance_retries_same_identity_then_succeeds() {
    if credential_child("dispatch_faults::proven_nonacceptance_retries_same_identity_then_succeeds")
    {
        return;
    }
    let f = Fixture::new(&[Behavior::CapacityTwice]).await;
    f.native("native0").await;
    let (status, value) = decode(f.response(false).await).await;
    assert_eq!(
        status, 200,
        "two positively nonaccepted capacity refusals must permit recovery"
    );
    assert_eq!(value["status"], "completed");
    assert_eq!(f.facts[0].starts.load(Ordering::SeqCst), 3);
    let ids = f.facts[0].request_ids.lock().unwrap();
    assert_eq!(ids.len(), 3);
    assert!(ids.iter().all(|id| id == &ids[0]));
}

#[tokio::test]
async fn uncertain_dispatch_never_replays_or_advertises_ready() {
    if credential_child("dispatch_faults::uncertain_dispatch_never_replays_or_advertises_ready") {
        return;
    }
    let f = Fixture::new(&[Behavior::Uncertain]).await;
    f.native("native0").await;
    let (status, value) = decode(f.response(false).await).await;
    assert_eq!(status, 502);
    assert_eq!(value["error"]["type"], "runtime_dispatch_failed");
    assert_eq!(f.facts[0].starts.load(Ordering::SeqCst), 1);
    assert_eq!(f.get("/v1/models", true).await.1["data"], json!([]));
}

fn assert_single_failed_terminal(events: &[serde_json::Value]) {
    assert_eq!(
        events
            .iter()
            .filter(|v| v["type"] == "response.failed")
            .count(),
        1
    );
    assert_eq!(events.last().unwrap()["type"], "response.failed");
    assert!(!events.iter().any(|v| v["type"] == "response.completed"));
}

#[tokio::test]
async fn accepted_faults_missing_terminal_and_tool_reason_fail_without_retry() {
    if credential_child(
        "dispatch_faults::accepted_faults_missing_terminal_and_tool_reason_fail_without_retry",
    ) {
        return;
    }
    for behavior in [
        Behavior::AcceptedFailure,
        Behavior::MissingTerminal,
        Behavior::ToolReason,
    ] {
        let f = Fixture::new(&[behavior]).await;
        f.native("native0").await;
        let response = f.response(true).await;
        assert_eq!(response.status(), 200);
        let text = response.text().await.unwrap();
        assert!(!text.contains(PRIVATE_ERROR));
        assert_single_failed_terminal(&sse(&text));
        assert_eq!(f.facts[0].starts.load(Ordering::SeqCst), 1);
        if matches!(behavior, Behavior::MissingTerminal) {
            assert_eq!(f.get("/v1/models", true).await.1["data"], json!([]));
        }
    }
}

async fn wait_until_not_advertised(f: &Fixture, end: tokio::time::Instant) {
    loop {
        let catalog = f.get("/v1/models", true).await.1;
        if catalog["data"] == json!([]) {
            break;
        }
        assert!(
            tokio::time::Instant::now() < end,
            "uncertain acceptance stayed advertised ready"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn wait_until_cancelled(f: &Fixture, end: tokio::time::Instant) {
    while !f.facts[0].cancelled.load(Ordering::SeqCst) {
        assert!(
            tokio::time::Instant::now() < end,
            "lost acknowledgement did not schedule cancellation"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

#[tokio::test]
async fn lost_acknowledgement_withdraws_readiness_without_replay() {
    if credential_child("dispatch_faults::lost_acknowledgement_withdraws_readiness_without_replay")
    {
        return;
    }
    let f = Fixture::new(&[Behavior::DelayedAck]).await;
    f.native("native0").await;
    let (status, value) = decode(f.response(false).await).await;
    assert_eq!(status, 502);
    assert_eq!(value["error"]["type"], "runtime_dispatch_failed");
    let end = tokio::time::Instant::now() + Duration::from_secs(2);
    wait_until_not_advertised(&f, end).await;
    wait_until_cancelled(&f, end).await;
    assert_eq!(f.facts[0].starts.load(Ordering::SeqCst), 1);
    let (_, states) = f.get("/runtime/status", true).await;
    assert_eq!(states["runtimes"][0]["model_ready"], false);
}
