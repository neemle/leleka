//! Plain text answers over HTTP and SSE: prompt, usage, ordering, finish reasons and stop literals.

use crate::harness::{Stack, assert_stream_invariants, body, sse_events, text_of, usage};
use leleka_backend_api::FinishReason;
use leleka_backend_api::scripted::Script;
use serde_json::{Value, json};

const COMMENTARY_PROMPT: &str =
    include_str!("../../../benchmarks/fixtures/responses/commentary-tool-prompt.json");

/// The text of the `response.output_text.delta` events, in order.
fn delta_text(events: &[Value]) -> String {
    events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect()
}

/// Usage is the engine's report, not a count of re-tokenized pieces.
fn assert_usage_is_the_engines(response: &Value) {
    assert_eq!(response["usage"]["input_tokens"], 11);
    assert_eq!(response["usage"]["output_tokens"], 5);
    assert_eq!(
        response["usage"]["input_tokens_details"]["cached_tokens"],
        4
    );
}

/// The engine never sees the HTTP layer's response ID; its own request identity is a UUID.
fn assert_request_identity_is_a_uuid(request_id: &str) {
    assert_eq!(request_id.len(), 36);
    assert!(
        request_id
            .chars()
            .all(|c| c == '-' || c.is_ascii_hexdigit())
    );
}

#[tokio::test]
async fn non_streaming_text_carries_the_rendered_prompt_and_engine_usage() {
    let stack = Stack::start("bw-nonstream").await;
    stack
        .engine
        .push(Script::stop_with(&["hel", "lo ", "жук"], usage(11, 5, 4)));
    let (status, text) = stack
        .post(
            "/v1/responses",
            &body(json!({"max_output_tokens": 64, "temperature": 0.5, "seed": 7})),
        )
        .await;
    assert_eq!(status, 200, "{text}");
    let response: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(response["status"], "completed");
    assert_eq!(text_of(&response), "hello жук");
    assert_usage_is_the_engines(&response);

    let requests = stack.engine.requests();
    assert_eq!(requests.len(), 1);
    let sent = &requests[0];
    assert_eq!(
        sent.prompt,
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(sent.max_output_tokens, 64);
    assert_eq!(sent.temperature_milli, 500);
    assert_eq!(sent.sampling.seed, Some(7));
    assert_request_identity_is_a_uuid(&sent.request_id);
    stack.finish().await;
}

#[tokio::test]
async fn the_engine_receives_exactly_the_fixture_prompt() {
    let stack = Stack::start("bw-prompt").await;
    let fixture: Value = serde_json::from_str(COMMENTARY_PROMPT).unwrap();
    stack
        .engine
        .push(Script::stop_with(&["ok"], usage(1, 1, 0)));
    let mut request = fixture["request"].clone();
    request["model"] = json!("fixture");
    let (status, text) = stack.post("/v1/responses", &request).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(
        stack.engine.requests()[0].prompt,
        fixture["rendered"].as_str().unwrap()
    );
    stack.finish().await;
}

#[tokio::test]
async fn streaming_text_is_ordered_with_one_terminal_and_the_same_bytes() {
    let stack = Stack::start("bw-stream").await;
    stack.engine.push(Script::stop_with(
        &["hel", "lo ", "ж", "ук"],
        usage(9, 4, 0),
    ));
    let (status, text) = stack
        .post("/v1/responses", &body(json!({"stream": true})))
        .await;
    assert_eq!(status, 200, "{text}");
    let events = sse_events(&text);
    assert_stream_invariants(&events);
    assert_eq!(events.last().unwrap()["type"], "response.completed");
    let deltas = delta_text(&events);
    assert_eq!(deltas, "hello жук");
    assert_eq!(
        events.last().unwrap()["response"]["usage"]["output_tokens"],
        4
    );
    stack.finish().await;
}

async fn assert_length_finish_is_incomplete(stack: &Stack) {
    stack.engine.push(Script::finishing(
        &["cut"],
        FinishReason::Length,
        usage(5, 1, 0),
    ));
    let (status, text) = stack
        .post("/v1/responses", &body(json!({"max_output_tokens": 1})))
        .await;
    assert_eq!(status, 200, "{text}");
    let response: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(response["status"], "incomplete");
    assert_eq!(
        response["incomplete_details"]["reason"],
        "max_output_tokens"
    );
}

async fn assert_length_stream_is_incomplete(stack: &Stack) {
    stack.engine.push(Script::finishing(
        &["cut"],
        FinishReason::Length,
        usage(5, 1, 0),
    ));
    let (_, text) = stack
        .post(
            "/v1/responses",
            &body(json!({"max_output_tokens": 1, "stream": true})),
        )
        .await;
    let events = sse_events(&text);
    assert_stream_invariants(&events);
    assert_eq!(events.last().unwrap()["type"], "response.incomplete");
}

#[tokio::test]
async fn length_finish_is_incomplete_and_tool_calls_reason_is_a_stop() {
    let stack = Stack::start("bw-length").await;
    assert_length_finish_is_incomplete(&stack).await;

    assert_length_stream_is_incomplete(&stack).await;

    // `tool_calls` from an engine carries no native calls here: tool calls come from the text.
    stack.engine.push(Script::finishing(
        &["done"],
        FinishReason::ToolCalls,
        usage(5, 1, 0),
    ));
    let (status, text) = stack.post("/v1/responses", &body(json!({}))).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap()["status"],
        "completed"
    );
    stack.finish().await;
}

/// One stop-literal case: the text ends before the literal, the engine is cancelled, the slot is free again.
async fn assert_stop_literal_is_hidden(name: &str, pieces: Vec<&str>) {
    let stack = Stack::start(&format!("bw-stop-{name}")).await;
    stack.engine.push(Script::hanging_after(&pieces));
    let (status, text) = stack
        .post("/v1/responses", &body(json!({"stream": true})))
        .await;
    assert_eq!(status, 200, "{text}");
    let events = sse_events(&text);
    assert_stream_invariants(&events);
    assert_eq!(
        events.last().unwrap()["type"],
        "response.completed",
        "{name}"
    );
    assert_eq!(delta_text(&events), "ok", "{name}");
    assert!(!text.contains("junk") && !text.contains("<|"), "{name}");
    assert_eq!(
        stack.engine.cancels().len(),
        1,
        "{name}: the engine was cancelled"
    );
    // The slot is free again.
    stack
        .engine
        .push(Script::stop_with(&["next"], usage(1, 1, 0)));
    let (status, _) = stack.post("/v1/responses", &body(json!({}))).await;
    assert_eq!(status, 200, "{name}");
    stack.finish().await;
}

#[tokio::test]
async fn a_stop_literal_ends_the_text_cancels_the_engine_and_never_reaches_the_client() {
    for (name, pieces) in [
        ("one", vec!["ok<|im_end|>junk"]),
        ("split", vec!["ok<|im", "_end", "|>junk"]),
        ("endoftext", vec!["ok", "<|endoftext|>", "junk"]),
    ] {
        assert_stop_literal_is_hidden(name, pieces).await;
    }
}

#[tokio::test]
async fn a_held_back_prefix_that_never_completes_is_delivered_at_the_end() {
    let stack = Stack::start("bw-heldback").await;
    stack
        .engine
        .push(Script::stop_with(&["a <|im", "_x"], usage(3, 2, 0)));
    let (status, text) = stack.post("/v1/responses", &body(json!({}))).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(text_of(&serde_json::from_str(&text).unwrap()), "a <|im_x");
    stack.finish().await;
}
