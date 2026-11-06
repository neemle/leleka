mod harness;
mod lifecycle;
mod stop_and_cli;

use crate::harness::OUTPUT;
use std::time::Duration;
use tokio::net::TcpListener;

// Same Rust test executable becomes a real isolated backend child. No Python,
// GPU, model download, request capture or running user endpoint is involved.
#[test]
#[ignore]
fn fixture() {
    let Ok(endpoint) = std::env::var("STRATA_WORKER_ENDPOINT") else {
        return;
    };
    assert!(std::env::var("STRATA_NODE_TOKEN").is_err());
    let model = std::env::var("STRATA_WORKER_MODEL").unwrap();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async move {
            let health_model = if model == "wrong" {
                "unexpected".to_string()
            } else {
                model.clone()
            };
            let router = axum::Router::new()
                .route(
                    "/health",
                    axum::routing::get(move || {
                        let model = health_model.clone();
                        async move {
                            axum::Json(
                                serde_json::json!({"status":"ok","loaded":true,"model":model}),
                            )
                        }
                    }),
                )
                .route(
                    "/v1/responses",
                    axum::routing::post(move || {
                        let slow = model == "slow";
                        async move {
                            if slow {
                                tokio::time::sleep(Duration::from_millis(600)).await;
                            }
                            (
                                [(axum::http::header::CONTENT_TYPE, "application/json")],
                                OUTPUT,
                            )
                        }
                    }),
                )
                .route(
                    "/exit",
                    axum::routing::get(|| async {
                        std::process::exit(7);
                        #[allow(unreachable_code)]
                        "exited"
                    }),
                );
            axum::serve(TcpListener::bind(endpoint).await.unwrap(), router)
                .await
                .unwrap();
        });
}
