//! Overlap, queueing, affinity and fragmented SSE.

use crate::harness::{Counting, TOKEN, config, held, request, server, status, wait_started};
use axum::body::{Body, Bytes};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use strata_desktop_core::gateway::Gateway;
use tokio::sync::{Notify, Semaphore};

#[tokio::test]
async fn three_http_requests_overlap_fourth_queues_and_affinity_is_preserved() {
    let c = Arc::new(Counting {
        started: AtomicUsize::new(0),
        notify: Notify::new(),
        release: Semaphore::new(0),
    });
    let a = server(
        Router::new()
            .route("/v1/responses", post(held))
            .with_state(c.clone()),
    )
    .await;
    let b = server(
        Router::new()
            .route("/v1/responses", post(held))
            .with_state(c.clone()),
    )
    .await;
    let d = server(
        Router::new()
            .route("/v1/responses", post(held))
            .with_state(c.clone()),
    )
    .await;
    let gateway = Gateway::with_token(config(&[&a, &b, &d]), TOKEN.into()).unwrap();
    let g = server(gateway.router()).await;
    let client = reqwest::Client::new();
    let mut jobs = Vec::new();
    for i in 0..3 {
        let r = request(
            &client,
            &g,
            json!({"model":"pool","input":format!("job-{i}")}),
        );
        jobs.push(tokio::spawn(async move {
            r.send().await.unwrap().text().await.unwrap()
        }));
    }
    wait_started(&c, 3).await;
    assert_eq!(status(&client, &g).await["pool"]["active"], 3);
    let r = request(&client, &g, json!({"model":"pool","input":"fourth"}));
    let fourth = tokio::spawn(async move { r.send().await.unwrap().text().await.unwrap() });
    tokio::time::timeout(Duration::from_secs(1), async {
        while status(&client, &g).await["pool"]["queued"] != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(c.started.load(Ordering::SeqCst), 3);
    c.release.add_permits(4);
    let mut models = std::collections::HashSet::new();
    let mut first = None;
    for (i, j) in jobs.into_iter().enumerate() {
        let v: Value = serde_json::from_str(&j.await.unwrap()).unwrap();
        assert_eq!(v["output"], format!("job-{i}"));
        models.insert(v["model"].as_str().unwrap().to_owned());
        first = Some(v);
    }
    assert_eq!(models.len(), 3);
    assert!(fourth.await.unwrap().contains("fourth"));
    let old = first.unwrap();
    c.release.add_permits(1);
    let next = request(
        &client,
        &g,
        json!({"model":"pool","input":"continuation","previous_response_id":old["id"]}),
    )
    .send()
    .await
    .unwrap();
    let next: Value = serde_json::from_str(&next.text().await.unwrap()).unwrap();
    assert_eq!(next["model"], old["model"]);
    let denied = request(
        &client,
        &g,
        json!({"model":"pool","previous_response_id":"unknown","input":"x"}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(denied.status(), 409);
}

#[tokio::test]
async fn fragmented_sse_tool_arguments_are_byte_identical() {
    let wire = "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"test\",\"arguments\":\"{\\\"a\\\":1}\"}}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"stream-1\",\"status\":\"completed\"}}\n\n";
    let a = server(Router::new().route(
        "/v1/responses",
        post(move |Json(v): Json<Value>| async move {
            assert_eq!(v["model"], "m0");
            assert_eq!(v["tools"][0]["name"], "test");
            let chunks: Vec<_> = wire
                .as_bytes()
                .chunks(3)
                .map(Bytes::copy_from_slice)
                .map(Ok::<_, std::io::Error>)
                .collect();
            (
                [("content-type", "text/event-stream")],
                Body::from_stream(futures_util::stream::iter(chunks)),
            )
        }),
    ))
    .await;
    let g = server(
        Gateway::with_token(config(&[&a]), TOKEN.into())
            .unwrap()
            .router(),
    )
    .await;
    let client = reqwest::Client::new();
    let r=request(&client,&g,json!({"model":"pool","stream":true,"input":"x","tools":[{"type":"function","name":"test","parameters":{"type":"object"}}]})).send().await.unwrap();
    assert_eq!(r.headers()["x-strata-deployment"], "d0");
    assert_eq!(r.text().await.unwrap(), wire);
    let s = status(&client, &g).await;
    assert_eq!(s["pool"]["active"], 0);
    assert_eq!(s["pool"]["workers"][0]["ready"], true);
}
