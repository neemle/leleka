//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::{adapters::ChannelEngine, worker::GenerationCommand};

/// Serve the router on a free port: its base URL and the task that runs it.
async fn spawn_router(state: &AppState) -> (String, tokio::task::JoinHandle<std::io::Result<()>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = router(state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    (url, server)
}

/// A wrong, malformed or repeated expected-pid header is refused and the lifecycle stays as it was.
async fn assert_wrong_pids_refused(
    client: &reqwest::Client,
    url: &str,
    state: &AppState,
    (path, initial): (&str, bool),
) {
    for (value, status) in [
        ("0".to_string(), 400),
        ("bad".into(), 400),
        ((std::process::id() + 1).to_string(), 409),
    ] {
        let response = client
            .post(format!("{url}/admin/{path}"))
            .header("x-strata-expected-pid", value)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), status);
        assert_eq!(state.lifecycle.snapshot().draining, initial);
    }
    let duplicate = client
        .post(format!("{url}/admin/{path}"))
        .header("x-strata-expected-pid", std::process::id())
        .header("x-strata-expected-pid", std::process::id())
        .send()
        .await
        .unwrap();
    assert_eq!(duplicate.status(), StatusCode::BAD_REQUEST);
    assert_eq!(state.lifecycle.snapshot().draining, initial);
}

#[tokio::test]
async fn conditional_admission_rejects_stale_or_ambiguous_pid_before_mutation() {
    let state = AppState::default();
    let (url, server) = spawn_router(&state).await;
    let client = reqwest::Client::new();
    for (path, initial) in [("drain", false), ("resume", true)] {
        state.lifecycle.set_draining(initial);
        assert_wrong_pids_refused(&client, &url, &state, (path, initial)).await;
        let response = client
            .post(format!("{url}/admin/{path}"))
            .header("x-strata-expected-pid", std::process::id())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let value: serde_json::Value =
            serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(value["server_pid"], std::process::id());
        assert_eq!(value["service"], "strata-control");
        assert_eq!(value["draining"], !initial);
    }
    server.abort();
    let _ = server.await;
}
async fn assert_drain_twice(client: &reqwest::Client, url: &str) {
    for _ in 0..2 {
        let response = client
            .post(format!("{url}/admin/drain"))
            .send()
            .await
            .unwrap();
        let data: serde_json::Value =
            serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(data["draining"], true);
        assert_eq!(data["drained"], true);
    }
}

/// An invalid body is refused with the drain status, not parsed, and counts as no request in flight.
async fn assert_draining_refuses_unparsed(client: &reqwest::Client, url: &str, state: &AppState) {
    let response = client
        .post(format!("{url}/v1/responses"))
        .header("content-type", "application/json")
        .body("invalid json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(response.text().await.unwrap().contains("runtime_draining"));
    assert_eq!(state.lifecycle.snapshot().requests_in_flight, 0);
}

async fn assert_not_drained_while_busy(state: &AppState) {
    let job = state.lifecycle.generation();
    assert_eq!(
        lifecycle_status(State(state.clone())).await.0["drained"],
        false
    );
    drop(job);
    state.engine.worker.write().await.state = WorkerState::Restarting;
    assert_eq!(
        lifecycle_status(State(state.clone())).await.0["drained"],
        false
    );
}

async fn assert_resume_is_idempotent(client: &reqwest::Client, url: &str) {
    for _ in 0..2 {
        let response = client
            .post(format!("{url}/admin/resume"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
}

async fn assert_invalid_json_is_refused(client: &reqwest::Client, url: &str) {
    let response = client
        .post(format!("{url}/v1/responses"))
        .header("content-type", "application/json")
        .body("invalid json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let _ = response.text().await.unwrap();
}

#[tokio::test]
async fn drain_rejects_new_requests_before_json_parsing_and_resume_is_idempotent() {
    let state = AppState::default();
    let (url, server) = spawn_router(&state).await;
    let client = reqwest::Client::new();
    assert_drain_twice(&client, &url).await;
    assert_draining_refuses_unparsed(&client, &url, &state).await;
    assert_not_drained_while_busy(&state).await;
    assert_resume_is_idempotent(&client, &url).await;
    assert_invalid_json_is_refused(&client, &url).await;
    server.abort();
}
async fn queue_one_command(sender: &tokio::sync::mpsc::Sender<GenerationCommand>) {
    let (result, _rx) = tokio::sync::oneshot::channel();
    sender
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: crate::wire::Generate {
                token_ids: vec![10],
                max_new: 1,
                ..Default::default()
            },
            result: crate::worker::GenerationResult::Buffered(result),
        })
        .await
        .unwrap();
}

fn assert_busy_metrics(body: &serde_json::Value) {
    assert_eq!(body["active"], true);
    assert!(body["active_elapsed_ms"].is_u64());
    assert_eq!(body["generation"]["started"], 1);
    assert_eq!(body["queue_capacity"], 2);
    assert_eq!(body["queue_used"], 1);
    assert!(body["generation"].get("active_since").is_none());
}

#[tokio::test]
async fn metrics_expose_activity_without_changing_discovery() {
    let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
    let state = AppState {
        engine: EngineLink {
            client: Some(ChannelEngine::shared(sender.clone())),
            ..Default::default()
        },
        ..Default::default()
    };
    let initial_status = serde_json::to_value(status(State(state.clone())).await.0).unwrap();
    let initial_metrics = metrics_document(&state, false).await;
    assert_eq!(initial_metrics["active"], false);
    assert!(initial_metrics["done_decode_tokens_per_second"].is_null());
    queue_one_command(&sender).await;
    state.engine.worker.write().await.metrics.start();
    let (url, server) = spawn_router(&state).await;
    let response = reqwest::get(format!("{url}/metrics")).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "application/json");
    let body: serde_json::Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_busy_metrics(&body);
    assert_eq!(
        serde_json::to_value(status(State(state.clone())).await.0).unwrap(),
        initial_status
    );
    receiver.recv().await.unwrap();
    assert_eq!(metrics_document(&state, false).await["queue_used"], 0);
    server.abort();
}
