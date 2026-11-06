//! The server, configuration and request builders of the gateway tests.

use axum::extract::State;
use axum::{Json, Router};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use strata_desktop_core::gateway::{Config, Deployment, Group};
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
        groups: nodes
            .iter()
            .enumerate()
            .map(|(i, _)| Group {
                id: format!("g{i}"),
                slots: 1,
                available_bytes: 100,
            })
            .collect(),
        deployments: nodes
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
            .collect(),
        aliases: BTreeMap::from([(
            "pool".into(),
            (0..nodes.len()).map(|i| format!("d{i}")).collect(),
        )]),
    }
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
