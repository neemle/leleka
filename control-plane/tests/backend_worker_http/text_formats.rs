//! Structured text formats and the prompts the contract refuses.

use crate::harness::{
    Stack, assert_stream_invariants, body, runtime_config, scripted_text, sse_events, text_of,
    usage,
};
use leleka_backend_api::scripted::{Script, ScriptedEngine};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use strata_control::backend_worker::{BackendWorkerConfig, run_backend_worker};
use strata_control::worker::{WorkerState, WorkerStatus};
use tokio::sync::{RwLock, mpsc, watch};

#[tokio::test]
async fn text_format_json_schema_accepts_valid_and_fails_invalid_output() {
    let stack = Stack::start("bw-schema").await;
    let format = json!({"type": "json_schema", "name": "result", "strict": true,
        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}});
    for stream in [false, true] {
        scripted_text(&stack.engine, "{\"ok\":true}", 4);
        let (status, text) = stack
            .post(
                "/v1/responses",
                &body(json!({"stream": stream, "text": {"format": format}})),
            )
            .await;
        assert_eq!(status, 200, "{text}");
        if stream {
            let events = sse_events(&text);
            assert_stream_invariants(&events);
            assert_eq!(events.last().unwrap()["type"], "response.completed");
        } else {
            let response: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(text_of(&response), "{\"ok\":true}");
        }

        scripted_text(&stack.engine, "{\"ok\":\"yes\"}", 4);
        let (status, text) = stack
            .post(
                "/v1/responses",
                &body(json!({"stream": stream, "text": {"format": format}})),
            )
            .await;
        if stream {
            assert_eq!(status, 200);
            let events = sse_events(&text);
            assert_stream_invariants(&events);
            assert_eq!(events.last().unwrap()["type"], "response.failed");
            assert!(
                !events
                    .iter()
                    .any(|e| e["type"] == "response.output_text.delta")
            );
        } else {
            assert_eq!(status, 502, "{text}");
        }
    }
    // The schema travels in the prompt (guidance), not as a decoding constraint.
    assert!(stack.engine.requests()[0].prompt.contains("\"ok\""));
    stack.finish().await;
}

#[tokio::test]
async fn text_the_contract_cannot_carry_is_refused_not_dropped() {
    let stack = Stack::start("bw-refuse").await;
    // Reasoning budget wrap-up needs token-level continuation.
    let (status, text) = stack
        .post(
            "/v1/responses",
            &body(json!({"reasoning": {"effort": "high"}, "reasoning_budget_tokens": 5})),
        )
        .await;
    assert_eq!(status, 400, "{text}");
    assert!(
        text.contains("reasoning_budget_tokens") && text.contains("unsupported_request_field"),
        "{text}"
    );
    // Per-request engine tuning is not part of the contract.
    let (status, text) = stack
        .post(
            "/v1/responses",
            &body(json!({"strata_tune": {"pcie_frac": 0.5}})),
        )
        .await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("strata_tune"), "{text}");
    // Sampling that is not exact thousandths is refused like the daemon does.
    let (status, text) = stack
        .post("/v1/responses", &body(json!({"temperature": 0.0005})))
        .await;
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("temperature"), "{text}");
    // None of these reached the engine.
    assert!(stack.engine.requests().is_empty());
    // And the worker is still serving.
    stack
        .engine
        .push(Script::stop_with(&["fine"], usage(1, 1, 0)));
    assert_eq!(stack.post("/v1/responses", &body(json!({}))).await.0, 200);
    stack.finish().await;
}

#[tokio::test]
async fn a_prompt_that_is_not_the_canonical_encoding_is_refused() {
    use strata_control::wire::Generate;
    use strata_control::worker::{GenerationCommand, GenerationResult};
    // Two merged tokens "he","ll" are the canonical encoding of "hell" as "hell"; this id sequence is not.
    let stack = Stack::start("bw-canonical").await;
    let he = stack.tokenizer.encode("he", false).unwrap();
    let ll = stack.tokenizer.encode("ll", false).unwrap();
    assert_eq!(stack.tokenizer.encode("hell", false).unwrap().len(), 1);
    let ids: Vec<u32> = he.iter().chain(ll.iter()).copied().collect();
    let (sender, receiver) = tokio::sync::oneshot::channel();
    // A second worker, fed the way the HTTP layer feeds it.
    let (requests, requests_rx) = mpsc::channel(1);
    let (_control, control_rx) = mpsc::channel(1);
    let (engine, handle) = ScriptedEngine::new(ScriptedEngine::fixture_descriptor());
    let status = Arc::new(RwLock::new(WorkerStatus::default()));
    let (_stop, stop_rx) = watch::channel(false);
    let config = BackendWorkerConfig {
        tokenizer: stack.tokenizer.clone(),
        model: ScriptedEngine::fixture_descriptor(),
        runtime: runtime_config(),
        max_context: 262_144,
        max_output_tokens: 4096,
        health_interval: Duration::from_millis(20),
        generation_timeout: None,
        stall_timeout: None,
        attach_retry: Duration::from_millis(20),
        cancel_drain_timeout: Duration::from_secs(1),
        prefix_view: None,
        memory_view: None,
    };
    tokio::spawn(run_backend_worker(
        Box::new(engine),
        config,
        status.clone(),
        stop_rx,
        requests_rx,
        control_rx,
    ));
    while status.read().await.state != WorkerState::Ready {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    requests
        .send(GenerationCommand {
            queue: None,
            activity: None,
            request: Generate {
                token_ids: ids,
                max_new: 8,
                ..Default::default()
            },
            result: GenerationResult::Buffered(sender),
        })
        .await
        .unwrap();
    let outcome = receiver.await.unwrap();
    let message = outcome.expect_err("a non-canonical prompt must not reach the engine");
    assert!(message.contains("canonical encoding"), "{message}");
    assert!(handle.requests().is_empty());
    stack.finish().await;
}

#[tokio::test]
async fn re_tokenized_pieces_keep_bytes_even_when_ids_differ_from_the_whole() {
    let stack = Stack::start("bw-merges").await;
    stack.engine.push(Script::stop_with(
        &["he", "l", "l", "o tool"],
        usage(3, 4, 0),
    ));
    let (status, text) = stack.post("/v1/responses", &body(json!({}))).await;
    assert_eq!(status, 200, "{text}");
    let response: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(text_of(&response), "hello tool");
    // Usage is what the engine counted (4), not what the merges make of the pieces.
    assert_eq!(response["usage"]["output_tokens"], 4);
    stack.finish().await;
}
