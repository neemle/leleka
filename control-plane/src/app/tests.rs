//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::{adapters::ChannelEngine, worker::GenerationCommand};

#[tokio::test]
async fn conditional_admission_rejects_stale_or_ambiguous_pid_before_mutation() {
    let state = AppState::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = router(state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let client = reqwest::Client::new();
    for (path, initial) in [("drain", false), ("resume", true)] {
        state.lifecycle.set_draining(initial);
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

#[tokio::test]
async fn drain_rejects_new_requests_before_json_parsing_and_resume_is_idempotent() {
    let state = AppState::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = router(state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let client = reqwest::Client::new();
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
    for _ in 0..2 {
        let response = client
            .post(format!("{url}/admin/resume"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
    let response = client
        .post(format!("{url}/v1/responses"))
        .header("content-type", "application/json")
        .body("invalid json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let _ = response.text().await.unwrap();
    server.abort();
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
    state.engine.worker.write().await.metrics.start();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/metrics", listener.local_addr().unwrap());
    let router = router(state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let response = reqwest::get(url).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "application/json");
    let body: serde_json::Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(body["active"], true);
    assert!(body["active_elapsed_ms"].is_u64());
    assert_eq!(body["generation"]["started"], 1);
    assert_eq!(body["queue_capacity"], 2);
    assert_eq!(body["queue_used"], 1);
    assert!(body["generation"].get("active_since").is_none());
    assert_eq!(
        serde_json::to_value(status(State(state.clone())).await.0).unwrap(),
        initial_status
    );
    receiver.recv().await.unwrap();
    assert_eq!(metrics_document(&state, false).await["queue_used"], 0);
    server.abort();
}
