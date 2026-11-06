//! The memory gate: reject reports, engine refusals, reconfiguration and stale reports.

use crate::harness::{Stack, request, usage};
use leleka_backend_api::ErrorCode;
use leleka_backend_api::scripted::Script;
use serde_json::{Value, json};
use std::time::Duration;

#[tokio::test]
async fn a_reject_report_closes_the_gate_with_503_and_retry_after_and_shed_still_serves() {
    let stack = Stack::start("mg-gate").await;
    stack.engine.push(Script::stop_with(&["ok"], usage()));
    assert_eq!(stack.post(&request(false)).await.status(), 200);

    stack.set_level("reject").await;
    let refused = stack.post(&request(false)).await;
    assert_eq!(refused.status(), 503);
    assert_eq!(refused.headers().get("retry-after").unwrap(), "7");
    let body: Value = serde_json::from_str(&refused.text().await.unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "memory_pressure", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("hard floor")
    );
    // the Chat Completions and Messages dialects get the same 503 with the same Retry-After
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"model": "fixture", "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": "fixture", "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/messages",
            json!({"model": "fixture", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        let r = stack
            .client
            .post(format!("{}{path}", stack.base))
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        let status = r.status();
        let retry = r
            .headers()
            .get("retry-after")
            .map(|v| v.to_str().unwrap().to_owned());
        let text = r.text().await.unwrap_or_default();
        assert_eq!(status, 503, "{path}: {text}");
        assert_eq!(
            retry.as_deref(),
            Some("7"),
            "{path} keeps Retry-After: {text}"
        );
    }
    // streaming requests are refused up front too: a proper 503, not a 200 SSE that fails inside
    let refused = stack.post(&request(true)).await;
    assert_eq!(refused.status(), 503);
    assert_eq!(
        stack.engine.requests().len(),
        1,
        "a refused request never reaches the engine"
    );

    stack.set_level("shed").await;
    stack.engine.push(Script::stop_with(&["ok"], usage()));
    assert_eq!(
        stack.post(&request(false)).await.status(),
        200,
        "shedding still serves"
    );
    stack.set_level("normal").await;
    stack.engine.push(Script::stop_with(&["ok"], usage()));
    assert_eq!(stack.post(&request(false)).await.status(), 200);

    let status: Value = serde_json::from_str(
        &stack
            .client
            .get(format!("{}/v1/status", stack.base))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(status["memory"]["gate"]["level"], "normal");
    assert_eq!(status["memory"]["gate_rejections"], 5);
    let metrics: Value = serde_json::from_str(
        &stack
            .client
            .get(format!("{}/metrics", stack.base))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(metrics["memory"]["gate_rejections"], 5);
    stack.finish().await;
}

#[tokio::test]
async fn an_engine_side_refusal_is_the_same_503_with_the_engines_retry_after() {
    let stack = Stack::start("mg-engine-refusal").await;
    stack.engine.push(Script::failing_after(&[], ErrorCode::ResourceExhausted, "memory_pressure: retry_after=9: 1.5 GiB available is within 0.25 GiB of the hard floor 2 GiB"));
    let refused = stack.post(&request(false)).await;
    let status = refused.status();
    let retry = refused
        .headers()
        .get("retry-after")
        .map(|v| v.to_str().unwrap().to_owned());
    let text = refused.text().await.unwrap();
    assert_eq!(status, 503, "{text}");
    assert_eq!(retry.as_deref(), Some("9"), "{text}");
    // and the worker is still fine afterwards
    stack.engine.push(Script::stop_with(&["ok"], usage()));
    assert_eq!(stack.post(&request(false)).await.status(), 200);
    stack.finish().await;
}

#[tokio::test]
async fn reconfigure_reaches_the_engine_and_answers_with_the_effective_settings_or_the_refusal() {
    let stack = Stack::start("mg-reconf").await;
    let post = |body: &str| reconfigure_request(&stack, body).send();
    let ok = post(r#"{"context_tokens":65536}"#).await.unwrap();
    assert_eq!(ok.status(), 200);
    let body: Value = serde_json::from_str(&ok.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "reconfigured");
    assert_eq!(body["settings"]["context_tokens"], 65536);
    let body: Value = serde_json::from_str(
        &post(r#"{"prefix_cache_tail":"reply"}"#)
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["settings"]["prefix_cache_tail"], "reply");
    // a refusal carries the engine's message and leaves the settings alone
    let refused = post(r#"{"bad":1}"#).await.unwrap();
    assert_eq!(refused.status(), 400);
    assert!(refused.text().await.unwrap().contains("bad setting"));
    assert_eq!(post("[1]").await.unwrap().status(), 400);
    assert_eq!(post("not json").await.unwrap().status(), 400);
    // the engine keeps serving afterwards
    stack.engine.push(Script::stop_with(&["ok"], usage()));
    assert_eq!(stack.post(&request(false)).await.status(), 200);
    stack.finish().await;
}

#[tokio::test]
async fn a_stale_or_garbage_report_never_blocks_traffic() {
    let stack = Stack::start("mg-stale").await;
    stack.engine.set_memory_report(Some("{not json".into()));
    tokio::time::sleep(Duration::from_millis(80)).await;
    stack.engine.push(Script::stop_with(&["ok"], usage()));
    assert_eq!(stack.post(&request(false)).await.status(), 200);
    stack.finish().await;
}

/// A `POST /v1/reconfigure` with `body` as JSON.
fn reconfigure_request(stack: &Stack, body: &str) -> reqwest::RequestBuilder {
    stack
        .client
        .post(format!("{}/v1/reconfigure", stack.base))
        .header("content-type", "application/json")
        .body(body.to_owned())
}
