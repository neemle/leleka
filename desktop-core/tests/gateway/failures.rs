//! Explicit failures: auth, saturation, interruption, binding and disconnect quarantine.

use crate::harness::{
    Counting, Server, TOKEN, config, gateway_server, held_server, request, server, status,
    wait_one_queued, wait_started,
};
use axum::body::{Body, Bytes};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::json;
use std::time::Duration;
use strata_desktop_core::gateway::Gateway;

async fn refuses_missing_token_and_unsupported_input(client: &reqwest::Client, g: &Server) {
    assert_eq!(
        client
            .get(format!("{}/v1/models", g.url))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        request(
            client,
            g,
            json!({"model":"pool","input":[{"type":"input_image","image_url":"x"}]})
        )
        .send()
        .await
        .unwrap()
        .status(),
        409
    );
}

#[tokio::test]
async fn auth_capabilities_and_queue_saturation_fail_explicitly() {
    let c = Counting::shared();
    let a = held_server(&c).await;
    let mut cfg = config(&[&a]);
    cfg.queue_limit = 1;
    cfg.queue_timeout_ms = 100;
    let g = gateway_server(cfg).await;
    let client = reqwest::Client::new();
    refuses_missing_token_and_unsupported_input(&client, &g).await;
    let r = request(&client, &g, json!({"model":"d0","input":"hold"}));
    let hold = tokio::spawn(async move { r.send().await.unwrap() });
    wait_started(&c, 1).await;
    let r = request(&client, &g, json!({"model":"d0","input":"wait"}));
    let wait = tokio::spawn(async move { r.send().await.unwrap() });
    wait_one_queued(&client, &g).await;
    assert_eq!(
        request(&client, &g, json!({"model":"d0","input":"overflow"}))
            .send()
            .await
            .unwrap()
            .status(),
        429
    );
    assert_eq!(wait.await.unwrap().status(), 504);
    c.release.add_permits(1);
    assert_eq!(hold.await.unwrap().status(), 200);
}

async fn created_only_upstream() -> Server {
    server(Router::new().route(
        "/v1/responses",
        post(|| async {
            (
                [("content-type", "text/event-stream")],
                "data: {\"type\":\"response.created\"}\n\n",
            )
        }),
    ))
    .await
}

async fn healthy_upstream() -> Server {
    server(Router::new().route(
        "/v1/responses",
        post(|| async { Json(json!({"id":"healthy","status":"completed"})) }),
    ))
    .await
}

#[tokio::test]
async fn interrupted_upstream_is_quarantined_without_stalling_other_nodes() {
    let a = created_only_upstream().await;
    let b = healthy_upstream().await;
    let g = gateway_server(config(&[&a, &b])).await;
    let client = reqwest::Client::new();
    let r = request(&client, &g, json!({"model":"d0","stream":true,"input":"x"}))
        .send()
        .await;
    if let Ok(r) = r {
        assert!(r.text().await.is_err());
    }
    let s = status(&client, &g).await;
    assert_eq!(s["pool"]["workers"][0]["ready"], false);
    assert_eq!(s["pool"]["active"], 0);
    assert_eq!(
        request(&client, &g, json!({"model":"pool","input":"healthy"}))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
}

#[tokio::test]
async fn rejects_public_endpoint_bind_and_duplicate_endpoints() {
    let fixture = server(Router::new()).await;
    let mut c = config(&[&fixture]);
    c.listen = "0.0.0.0:1234".parse().unwrap();
    assert!(Gateway::with_token(c, TOKEN.into()).is_err());
    let mut c = config(&[&fixture]);
    c.deployments[0].endpoint = "http://192.0.2.1:80".into();
    assert!(Gateway::with_token(c, TOKEN.into()).is_err());
    let c = config(&[&fixture, &fixture]);
    assert!(Gateway::with_token(c, TOKEN.into()).is_err());
}

/// An upstream that sends one event and then hangs.
async fn hanging_upstream() -> Server {
    server(Router::new().route(
        "/v1/responses",
        post(|| async {
            let initial = futures_util::stream::once(async {
                Ok::<_, std::io::Error>(Bytes::from_static(
                    b"data: {\"type\":\"response.created\"}\n\n",
                ))
            });
            (
                [("content-type", "text/event-stream")],
                Body::from_stream(initial.chain(futures_util::stream::pending())),
            )
        }),
    ))
    .await
}

#[tokio::test]
async fn client_disconnect_quarantines_worker_until_verified_recovery() {
    let a = hanging_upstream().await;
    let g = gateway_server(config(&[&a])).await;
    let client = reqwest::Client::new();
    let r = request(&client, &g, json!({"model":"d0","stream":true,"input":"x"}))
        .send()
        .await
        .unwrap();
    let mut stream = r.bytes_stream();
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let s = status(&client, &g).await;
            if s["pool"]["workers"][0]["ready"] == false {
                assert_eq!(s["pool"]["active"], 0);
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}
