//! Unit tests of the readiness wait: a managed readiness needs the exact numeric process id while a plain wait stays
//! compatible, admission refuses the wrong endpoint and never replays a failed POST, and the origin and budgets are
//! validated before any network call.

use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn args(url: &str) -> Vec<String> {
    ["--url", url, "--model", "fixture"]
        .map(str::to_owned)
        .to_vec()
}

/// Serve `router` on an ephemeral loopback port; the origin and the server task come back.
async fn serve(router: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    (url, server)
}

async fn stop(server: tokio::task::JoinHandle<()>) {
    server.abort();
    let _ = server.await;
}

/// `/status` of a ready server that reports `reported` as its pid (or none).
fn status_router(reported: Option<Value>) -> axum::Router {
    let mut body =
        json!({"service":"leleka-control-plane", "model":"fixture", "ready":true, "worker":"ready"});
    if let Some(value) = reported {
        body["server_pid"] = value;
    }
    axum::Router::new().route(
        "/status",
        axum::routing::get(move || async move { axum::Json(body) }),
    )
}

/// `/admin/lifecycle` reports `reported_pid`; `/admin/drain` counts its posts and fails.
fn admission_router(reported_pid: u32, observed: Arc<AtomicUsize>) -> axum::Router {
    let value = json!({
        "service": "leleka-control-plane", "model": "fixture", "server_pid": reported_pid,
        "shutting_down": false, "draining": false, "drained": false,
        "requests_in_flight": 0, "generation_jobs": 0, "worker": "ready",
    });
    axum::Router::new()
        .route(
            "/admin/lifecycle",
            axum::routing::get(move || async move { axum::Json(value) }),
        )
        .route(
            "/admin/drain",
            axum::routing::post(move |headers: axum::http::HeaderMap| async move {
                assert_eq!(headers["x-strata-expected-pid"], "123");
                observed.fetch_add(1, Ordering::SeqCst);
                axum::http::StatusCode::INTERNAL_SERVER_ERROR
            }),
        )
}

#[tokio::test]
async fn managed_readiness_requires_exact_numeric_pid_but_plain_wait_is_compatible() {
    for reported in [
        None,
        Some(json!(123)),
        Some(json!(124)),
        Some(json!("123")),
        Some(json!(0)),
    ] {
        let (url, server) = serve(status_router(reported.clone())).await;
        let managed = Waiter::new(&args(&url)).unwrap().wait(Some(123)).await;
        assert_eq!(managed.is_ok(), reported == Some(json!(123)));
        if let Ok(value) = managed {
            assert_eq!(value["server_pid"], 123);
        }
        let plain = run(&args(&url)).await.unwrap();
        assert_eq!(plain["ready"], true);
        assert!(plain.get("server_pid").is_none());
        stop(server).await;
    }
}

#[tokio::test]
async fn admission_refuses_wrong_endpoint_and_never_replays_failed_post() {
    for reported_pid in [124, 123] {
        let calls = Arc::new(AtomicUsize::new(0));
        let (url, server) = serve(admission_router(reported_pid, calls.clone())).await;
        assert!(
            Waiter::new(&args(&url))
                .unwrap()
                .admission(123, true)
                .await
                .is_err()
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            usize::from(reported_pid == 123)
        );
        stop(server).await;
    }
}

#[test]
fn validates_origin_and_budgets_before_network_or_credentials() {
    for url in ["http://127.0.0.1:18082", "http://[::1]:18082/"] {
        let options = parse(&args(url)).unwrap();
        assert_eq!(options.url.path(), "/status");
    }
    for url in [
        "https://127.0.0.1",
        "http://localhost",
        "http://192.0.2.1",
        "http://key@127.0.0.1",
        "http://127.0.0.1/status",
        "http://127.0.0.1?key=x",
        "http://127.0.0.1#x",
        "http://127.0.0.1:0",
    ] {
        assert!(parse(&args(url)).is_err());
    }
    for budget in ["0", "3601", "-1", "nan"] {
        let mut args = args("http://127.0.0.1");
        args.extend(["--timeout-s".into(), budget.into()]);
        assert!(parse(&args).is_err());
    }
    let mut repeated = args("http://127.0.0.1");
    repeated.extend(["--model".into(), "other".into()]);
    assert!(parse(&repeated).is_err());
}
