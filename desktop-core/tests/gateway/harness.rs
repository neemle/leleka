//! The server, configuration and request builders of the gateway tests.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use strata_desktop_core::gateway::{Config, Deployment, Gateway, Group};
use tokio::sync::{Notify, Semaphore};
use tokio::task::JoinHandle;

pub(super) const TOKEN: &str = "synthetic-test-token-no-secret";

pub(super) struct Server {
    pub(super) url: String,
    pub(super) task: JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(super) async fn server(router: Router) -> Server {
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    let task = tokio::spawn(async move {
        axum::serve(socket, router).await.unwrap();
    });
    Server { url, task }
}

pub(super) fn config(nodes: &[&Server]) -> Config {
    Config {
        schema_version: 1,
        listen: "127.0.0.1:0".parse().unwrap(),
        token_env: "UNUSED".into(),
        queue_limit: 2,
        queue_timeout_ms: 1000,
        request_timeout_ms: 3000,
        groups: groups_for(nodes),
        deployments: deployments_for(nodes),
        aliases: BTreeMap::from([(
            "pool".into(),
            (0..nodes.len()).map(|i| format!("d{i}")).collect(),
        )]),
    }
}

fn groups_for(nodes: &[&Server]) -> Vec<Group> {
    (0..nodes.len())
        .map(|i| Group {
            id: format!("g{i}"),
            slots: 1,
            available_bytes: 100,
        })
        .collect()
}

fn deployments_for(nodes: &[&Server]) -> Vec<Deployment> {
    nodes
        .iter()
        .enumerate()
        .map(|(i, n)| Deployment {
            id: format!("d{i}"),
            model: format!("m{i}"),
            endpoint: n.url.clone(),
            token_env: None,
            group: format!("g{i}"),
            slots: 1,
            request_bytes: 100,
            capabilities: vec!["responses".into(), "tools".into()],
        })
        .collect()
}

/// A gateway router over `cfg`, served on a free loopback port.
pub(super) async fn gateway_server(cfg: Config) -> Server {
    server(Gateway::with_token(cfg, TOKEN.into()).unwrap().router()).await
}

pub(super) fn request(
    client: &reqwest::Client,
    g: &Server,
    value: Value,
) -> reqwest::RequestBuilder {
    client
        .post(format!("{}/v1/responses", g.url))
        .bearer_auth(TOKEN)
        .header("content-type", "application/json")
        .body(value.to_string())
}

pub(super) async fn status(client: &reqwest::Client, g: &Server) -> Value {
    let text = client
        .get(format!("{}/pool/status", g.url))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    serde_json::from_str(&text).unwrap()
}

pub(super) struct Counting {
    pub(super) started: AtomicUsize,
    pub(super) notify: Notify,
    pub(super) release: Semaphore,
}

pub(super) async fn held(State(c): State<Arc<Counting>>, Json(v): Json<Value>) -> Json<Value> {
    let id = c.started.fetch_add(1, Ordering::SeqCst);
    c.notify.notify_one();
    c.release.acquire().await.unwrap().forget();
    Json(
        json!({"id":format!("response-{id}"),"status":"completed","model":v["model"],"output":v["input"]}),
    )
}

pub(super) async fn wait_started(c: &Counting, n: usize) {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let notified = c.notify.notified();
            if c.started.load(Ordering::SeqCst) >= n {
                return;
            }
            notified.await;
        }
    })
    .await
    .unwrap();
}

impl Counting {
    pub(super) fn shared() -> Arc<Counting> {
        Arc::new(Counting {
            started: AtomicUsize::new(0),
            notify: Notify::new(),
            release: Semaphore::new(0),
        })
    }
}

/// A node whose `/v1/responses` holds every request until a permit is released.
pub(super) async fn held_server(c: &Arc<Counting>) -> Server {
    server(
        Router::new()
            .route("/v1/responses", post(held))
            .with_state(c.clone()),
    )
    .await
}

/// Waits until exactly one request of the pool is queued.
pub(super) async fn wait_one_queued(client: &reqwest::Client, g: &Server) {
    tokio::time::timeout(Duration::from_secs(1), async {
        while status(client, g).await["pool"]["queued"] != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}
