//! Overlap, queueing, affinity and fragmented SSE.

use crate::harness::{
    Counting, Server, TOKEN, config, gateway_server, held_server, request, server, status,
    wait_one_queued, wait_started,
};
use axum::body::{Body, Bytes};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use std::sync::atomic::Ordering;
use strata_desktop_core::gateway::Gateway;

fn spawn_text(r: reqwest::RequestBuilder) -> tokio::task::JoinHandle<String> {
    tokio::spawn(async move { r.send().await.unwrap().text().await.unwrap() })
}

/// Awaits the three overlapping jobs: every answer echoes its job and they ran on three models.
async fn three_distinct_answers(jobs: Vec<tokio::task::JoinHandle<String>>) -> Value {
    let mut models = std::collections::HashSet::new();
    let mut first = None;
    for (i, j) in jobs.into_iter().enumerate() {
        let v: Value = serde_json::from_str(&j.await.unwrap()).unwrap();
        assert_eq!(v["output"], format!("job-{i}"));
        models.insert(v["model"].as_str().unwrap().to_owned());
        first = Some(v);
    }
    assert_eq!(models.len(), 3);
    first.unwrap()
}

async fn continuation_keeps_its_worker(client: &reqwest::Client, g: &Server, old: &Value) {
    let next = request(
        client,
        g,
        json!({"model":"pool","input":"continuation","previous_response_id":old["id"]}),
    )
    .send()
    .await
    .unwrap();
    let next: Value = serde_json::from_str(&next.text().await.unwrap()).unwrap();
    assert_eq!(next["model"], old["model"]);
    let denied = request(
        client,
        g,
        json!({"model":"pool","previous_response_id":"unknown","input":"x"}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(denied.status(), 409);
}

fn spawn_three_jobs(client: &reqwest::Client, g: &Server) -> Vec<tokio::task::JoinHandle<String>> {
    (0..3)
        .map(|i| {
            let body = json!({"model":"pool","input":format!("job-{i}")});
            spawn_text(request(client, g, body))
        })
        .collect()
}

#[tokio::test]
async fn three_http_requests_overlap_fourth_queues_and_affinity_is_preserved() {
    let c = Counting::shared();
    let a = held_server(&c).await;
    let b = held_server(&c).await;
    let d = held_server(&c).await;
    let gateway = Gateway::with_token(config(&[&a, &b, &d]), TOKEN.into()).unwrap();
    let g = server(gateway.router()).await;
    let client = reqwest::Client::new();
    let jobs = spawn_three_jobs(&client, &g);
    wait_started(&c, 3).await;
    assert_eq!(status(&client, &g).await["pool"]["active"], 3);
    let fourth = spawn_text(request(
        &client,
        &g,
        json!({"model":"pool","input":"fourth"}),
    ));
    wait_one_queued(&client, &g).await;
    assert_eq!(c.started.load(Ordering::SeqCst), 3);
    c.release.add_permits(4);
    let old = three_distinct_answers(jobs).await;
    assert!(fourth.await.unwrap().contains("fourth"));
    c.release.add_permits(1);
    continuation_keeps_its_worker(&client, &g, &old).await;
}

const FRAGMENTED_WIRE: &str = concat!(
    "event: response.output_item.done\n",
    "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"c1\",",
    "\"name\":\"test\",\"arguments\":\"{\\\"a\\\":1}\"}}\n\n",
    "event: response.completed\n",
    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"stream-1\",\"status\":\"completed\"}}\n\n"
);

/// An upstream that answers with `FRAGMENTED_WIRE` cut into 3-byte chunks.
async fn fragmented_upstream(Json(v): Json<Value>) -> impl axum::response::IntoResponse {
    assert_eq!(v["model"], "m0");
    assert_eq!(v["tools"][0]["name"], "test");
    let chunks: Vec<_> = FRAGMENTED_WIRE
        .as_bytes()
        .chunks(3)
        .map(Bytes::copy_from_slice)
        .map(Ok::<_, std::io::Error>)
        .collect();
    (
        [("content-type", "text/event-stream")],
        Body::from_stream(futures_util::stream::iter(chunks)),
    )
}

#[tokio::test]
async fn fragmented_sse_tool_arguments_are_byte_identical() {
    let wire = FRAGMENTED_WIRE;
    let a = server(Router::new().route("/v1/responses", post(fragmented_upstream))).await;
    let g = gateway_server(config(&[&a])).await;
    let client = reqwest::Client::new();
    let tool = json!({"type":"function","name":"test","parameters":{"type":"object"}});
    let r = request(
        &client,
        &g,
        json!({"model":"pool","stream":true,"input":"x","tools":[tool]}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(r.headers()["x-strata-deployment"], "d0");
    assert_eq!(r.text().await.unwrap(), wire);
    let s = status(&client, &g).await;
    assert_eq!(s["pool"]["active"], 0);
    assert_eq!(s["pool"]["workers"][0]["ready"], true);
}
