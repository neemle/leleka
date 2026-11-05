//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn args(url: &str) -> Vec<String> {
    ["--url", url, "--model", "fixture"]
        .map(str::to_owned)
        .to_vec()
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
        let mut body =
            json!({"service":"strata-control", "model":"fixture", "ready":true, "worker":"ready"});
        if let Some(value) = reported.clone() {
            body["server_pid"] = value;
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = axum::Router::new().route(
            "/status",
            axum::routing::get(move || async move { axum::Json(body) }),
        );
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let managed = Waiter::new(&args(&url)).unwrap().wait(Some(123)).await;
        assert_eq!(managed.is_ok(), reported == Some(json!(123)));
        if let Ok(value) = managed {
            assert_eq!(value["server_pid"], 123);
        }
        let plain = run(&args(&url)).await.unwrap();
        assert_eq!(plain["ready"], true);
        assert!(plain.get("server_pid").is_none());
        server.abort();
        let _ = server.await;
    }
}

#[tokio::test]
async fn admission_refuses_wrong_endpoint_and_never_replays_failed_post() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    for reported_pid in [124, 123] {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let value = json!({"service":"strata-control","model":"fixture","server_pid":reported_pid,
            "shutting_down":false,"draining":false,"drained":false,"requests_in_flight":0,"generation_jobs":0,"worker":"ready"});
        let app = axum::Router::new()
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
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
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
        server.abort();
        let _ = server.await;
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
