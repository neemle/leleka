//! 256 generations in one epoch and the prefix summary on v1 status.

use crate::harness::{Runtime, Stack, body, ready, usage};
use leleka_backend_api::scripted::Script;
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use leleka_control_plane::worker::WorkerState;

/// The runtime used to remember every accepted request identity for the life of an epoch and refuse new work
/// after 256, so a long agent session ended with `generation_capacity` (found by the e2e run on the 5090 design
/// review). The ledger is now a bounded window (`RecentIds`): the 257th and every later generation is served.
#[tokio::test(flavor = "multi_thread")]
async fn serves_more_than_256_generations_in_one_runtime_epoch() {
    let runtime = Runtime::start(None).await;
    runtime.operator_loads_the_model().await;
    runtime
        .engine
        .respond_with(|_| Script::stop_with(&["x"], usage(1, 1)));
    let stack = Stack::start("chain-limit", runtime.address).await;
    stack.wait_state(WorkerState::Ready).await;
    for index in 0..300 {
        let (status, text) = stack.post("/v1/responses", &body(json!({}))).await;
        assert_eq!(status, 200, "request {index}: {text}");
    }
    stack.finish().await;
    runtime.stop().await;
}

async fn get_status(stack: &Stack) -> Value {
    let text = stack
        .client
        .get(format!("{}/v1/status", stack.base))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    serde_json::from_str::<Value>(&text).unwrap()
}

fn engine_prefix_summary() -> Value {
    json!({
        "version": 1, "chain_version": 1, "namespace": "00000000000000ab", "block_tokens": 2048,
        "budget_bytes": 1u64 << 30, "used_bytes": 1u64 << 20, "nodes": 2, "blocks": 6, "truncated": false,
        "heads": [{"h": "00000000000000a1", "tokens": 4096}, {"h": "00000000000000a2", "tokens": 12288}],
        "stats": {"requests": 3, "hits": 1, "shared_hits": 1, "misses": 2, "reused_tokens": 4096,
                  "prompt_tokens": 9000, "admitted": 2, "rejected": 0, "evicted": 0},
    })
}

async fn wait_for_prefix_cache(stack: &Stack) -> Value {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let status = get_status(stack).await;
        if status["prefix_cache"].is_object() {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "the summary never reached /v1/status"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn prefix_match_answers_the_longest_cached_prefix(stack: &Stack) {
    let (code, text) = stack
        .post(
            "/v1/prefix_match",
            &json!({"namespace": "00000000000000ab",
                "block_hashes": ["00000000000000a1", "00000000000000aa", "00000000000000a2"]}),
        )
        .await;
    assert_eq!(code, 200, "{text}");
    let answer: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        (
            answer["cached_tokens"].as_u64(),
            answer["block_tokens"].as_u64()
        ),
        (Some(12288), Some(2048))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_engines_prefix_summary_reaches_v1_status_and_answers_prefix_match() {
    let (runtime, stack) = ready("chain-prefix").await;

    // an engine without a prefix cache reports none
    assert_eq!(get_status(&stack).await["prefix_cache"], Value::Null);

    // the engine's cache summary travels runtime -> snapshot (gRPC) -> worker health tick -> /v1/status
    runtime
        .engine
        .set_prefix_summary(Some(engine_prefix_summary().to_string()));
    let status = wait_for_prefix_cache(&stack).await;
    assert_eq!(status["prefix_cache"]["namespace"], "00000000000000ab");
    assert_eq!(status["prefix_cache"]["heads"].as_array().unwrap().len(), 2);

    prefix_match_answers_the_longest_cached_prefix(&stack).await;

    // the cache goes away (the engine restarted without it): the view clears
    runtime.engine.set_prefix_summary(None);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !get_status(&stack).await["prefix_cache"].is_null() {
        assert!(Instant::now() < deadline, "the summary never cleared");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    stack.finish().await;
    runtime.stop().await;
}
