//! Catalog, auth, explicit load refusal and the ordered SSE terminal over HTTP/2.

use crate::harness::{Behavior, Fixture, credential_child, sse};
use leleka_backend_api as api;
use serde_json::json;
use std::sync::atomic::Ordering;

const PLE_PROFILE: &str = "qwen38-flash-next-ple-l2-cache64-v1";

fn ple_load_command(epoch: &str) -> serde_json::Value {
    json!({
        "model": "native0",
        "operation_id": uuid::Uuid::new_v4().to_string(),
        "epoch": epoch,
        "mode": "kar-ple",
        "profile_id": PLE_PROFILE,
    })
}

fn assert_native_then_ple_loads(configs: &[api::RuntimeConfig]) {
    assert_eq!(configs.len(), 2);
    assert_eq!(configs[0].inference_mode, api::InferenceMode::Native);
    assert!(!configs[0].allow_experimental);
    let mode = &configs[1].inference_mode;
    assert!(
        matches!(mode, api::InferenceMode::ExperimentalKarPle { profile_id } if profile_id == PLE_PROFILE)
    );
    assert!(configs[1].allow_experimental);
}

#[tokio::test]
async fn catalog_auth_explicit_load_refusal_preserves_other_members() {
    if credential_child("text_flow::catalog_auth_explicit_load_refusal_preserves_other_members") {
        return;
    }
    let f = Fixture::new(&[Behavior::Complete, Behavior::Complete]).await;
    assert_eq!(f.get("/v1/models", false).await.0, 401);
    assert_eq!(f.get("/v1/models", true).await.1["data"], json!([]));
    let epoch = f.epoch("native0").await;
    let absent =
        json!({"model":"native0","operation_id":uuid::Uuid::new_v4().to_string(),"epoch":epoch});
    assert_eq!(f.post("/runtime/load", absent).await.0, 400);
    assert!(f.facts[0].loads.lock().unwrap().is_empty());
    f.native("native0").await;
    f.native("native1").await;
    let ple = ple_load_command(&epoch);
    assert_eq!(f.post("/runtime/load", ple.clone()).await.0, 200);
    assert_eq!(f.outcome(&ple).await["state"], 3);
    assert_native_then_ple_loads(&f.facts[0].loads.lock().unwrap().clone());
    let catalog = f.get("/v1/models", true).await.1;
    let ids = catalog["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["id"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(ids, ["native0", "native1"]);
    assert_eq!(f.facts[0].starts.load(Ordering::SeqCst), 0);
}

const TEXT_EVENT_TYPES: [&str; 9] = [
    "response.created",
    "response.in_progress",
    "response.output_item.added",
    "response.content_part.added",
    "response.output_text.delta",
    "response.output_text.done",
    "response.content_part.done",
    "response.output_item.done",
    "response.completed",
];

#[tokio::test]
async fn actual_http2_text_maps_single_ordered_sse_terminal() {
    if credential_child("text_flow::actual_http2_text_maps_single_ordered_sse_terminal") {
        return;
    }
    let f = Fixture::new(&[Behavior::Complete]).await;
    f.native("native0").await;
    let response = f.response(true).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let events = sse(&response.text().await.unwrap());
    let types = events
        .iter()
        .map(|v| v["type"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(types, TEXT_EVENT_TYPES);
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], i);
    }
    assert_eq!(events[4]["delta"], "Літерал");
    assert_eq!(events[8]["response"]["usage"]["total_tokens"], 8);
    assert_eq!(f.facts[0].starts.load(Ordering::SeqCst), 1);
}
