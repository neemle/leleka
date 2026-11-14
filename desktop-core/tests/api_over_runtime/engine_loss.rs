//! Client disconnect, engine failure and a restarted runtime.

use crate::harness::{Runtime, Stack, assert_one_terminal, body, sse_events, text_of, usage};
use leleka_backend_api::scripted::Script;
use serde_json::json;
use std::time::Duration;
use leleka_control_plane::worker::WorkerState;

/// Opens a streaming response and reads until the first text delta arrived.
async fn stream_until_first_delta(stack: &Stack) -> reqwest::Response {
    let mut response = stack
        .client
        .post(format!("{}/v1/responses", stack.base))
        .header("content-type", "application/json")
        .body(body(json!({"stream": true})).to_string())
        .send()
        .await
        .unwrap();
    let mut seen = String::new();
    while !seen.contains("response.output_text.delta") {
        let chunk = tokio::time::timeout(Duration::from_secs(10), response.chunk())
            .await
            .unwrap()
            .unwrap()
            .expect("stream ended early");
        seen.push_str(&String::from_utf8_lossy(&chunk));
    }
    response
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_disconnect_cancels_through_grpc_and_the_next_request_is_served() {
    let runtime = Runtime::start(None).await;
    runtime.operator_loads_the_model().await;
    let stack = Stack::start("chain-cancel", runtime.address).await;
    stack.wait_state(WorkerState::Ready).await;

    runtime.engine.push(Script::hanging_after(&["start"]));
    let response = stream_until_first_delta(&stack).await;
    drop(response);
    tokio::time::timeout(Duration::from_secs(10), async {
        while runtime.engine.is_generating() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the engine generation was cancelled");
    assert_eq!(runtime.engine.cancels().len(), 1);

    runtime
        .engine
        .push(Script::stop_with(&["again"], usage(2, 1)));
    let (status, text) = stack.post("/v1/responses", &body(json!({}))).await;
    assert_eq!(status, 200, "{text}");
    stack.finish().await;
    runtime.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_engine_failure_and_a_dying_engine_both_end_the_sse_stream_with_response_failed() {
    let runtime = Runtime::start(None).await;
    runtime.operator_loads_the_model().await;
    let stack = Stack::start("chain-faults", runtime.address).await;
    stack.wait_state(WorkerState::Ready).await;

    runtime.engine.push(Script::failing_after(
        &["par"],
        leleka_backend_api::ErrorCode::Internal,
        "scripted failure",
    ));
    let (_, text) = stack
        .post("/v1/responses", &body(json!({"stream": true})))
        .await;
    let events = sse_events(&text);
    assert_one_terminal(&events);
    assert_eq!(events.last().unwrap()["type"], "response.failed");

    // The engine behind the runtime vanishes mid-generation.
    runtime.engine.push(Script::dying_after(&["half"]));
    let (status, text) = stack
        .post("/v1/responses", &body(json!({"stream": true})))
        .await;
    assert_eq!(status, 200, "{text}");
    let events = sse_events(&text);
    assert_one_terminal(&events);
    assert_eq!(events.last().unwrap()["type"], "response.failed");
    stack.finish().await;
    runtime.stop().await;
}

/// The runtime process restarts (new epoch, no model): readiness drops by itself, requests are
/// refused, and once the operator loads the model again the API serves without a restart.
#[tokio::test(flavor = "multi_thread")]
async fn a_restarted_runtime_flips_readiness_and_is_reattached_after_the_operator_reloads() {
    let runtime = Runtime::start(None).await;
    runtime.operator_loads_the_model().await;
    let address = runtime.address;
    let stack = Stack::start("chain-restart", address).await;
    stack.wait_state(WorkerState::Ready).await;

    runtime.stop().await;
    stack.wait_state(WorkerState::Restarting).await;
    let (status, text) = stack.post("/v1/responses", &body(json!({}))).await;
    assert_eq!(status, 503, "{text}");

    // Same port, new process: new epoch, nothing loaded until the operator says so.
    let reborn = Runtime::start(Some(address)).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_ne!(stack.status.read().await.state, WorkerState::Ready);
    reborn.operator_loads_the_model().await;
    stack.wait_state(WorkerState::Ready).await;
    reborn
        .engine
        .push(Script::stop_with(&["back"], usage(2, 1)));
    let (status, text) = stack.post("/v1/responses", &body(json!({}))).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(text_of(&serde_json::from_str(&text).unwrap()), "back");
    stack.finish().await;
    reborn.stop().await;
}
