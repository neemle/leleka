//! Live tool-call streaming: validated calls before done, unfinished calls and schema violations.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer};
use super::live::{assert_sequence, done, feed_tokens, finish_stream, next_event};
use crate::responses::StreamEnv as Env;
use axum::body::Body;
use std::fs;
use tokio::sync::mpsc;

const CHECKING_CALL: &str = concat!(
    "Checking.\n<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n",
    "</tool_call>"
);

/// Frames up to and including the one that completes the call's arguments.
async fn read_until_call_done(body: &mut Body) -> Vec<Value> {
    let mut events = Vec::new();
    loop {
        let event = next_event(body, 2).await;
        let finished = event["type"] == "response.function_call_arguments.done";
        events.push(event);
        if finished {
            return events;
        }
    }
}

fn strict_lookup_request() -> CreateRequest {
    let parameters = json!({
        "type":"object","properties":{"city":{"type":"string"}},
        "required":["city"],"additionalProperties":false
    });
    make_request(json!({
        "reasoning": {"effort": "none"},
        "tools": [{"type":"function","name":"lookup","parameters":parameters}]
    }))
}

fn assert_call_published_before_done(events: &[Value]) {
    assert!(
        events
            .iter()
            .any(|event| event["type"] == "response.output_text.delta")
    );
    assert!(
        events
            .iter()
            .all(|event| event["type"] != "response.completed")
    );
    assert_eq!(events.last().unwrap()["arguments"], "{\"city\":\"Oslo\"}");
}

#[tokio::test]
async fn live_tool_stream_emits_validated_call_before_done() {
    let (tokenizer, root) = test_tokenizer();
    let (engine_events, source) = mpsc::channel(4096);
    let mut body = stream_live_text(
        strict_lookup_request(),
        tokenizer.clone(),
        source,
        Env::none(),
    )
    .into_body();
    let ids = tokenizer.encode(CHECKING_CALL, false).unwrap();
    feed_tokens(&engine_events, &ids).await;
    let mut events = read_until_call_done(&mut body).await;
    assert_call_published_before_done(&events);
    let finished = done(ids.len() as u64, 5, Finish::Stop);
    events.extend(finish_stream(engine_events, &mut body, finished).await);
    assert_sequence(&events);
    assert_eq!(events.last().unwrap()["type"], "response.completed");
    let output = &events.last().unwrap()["response"]["output"];
    assert_eq!(output[0]["content"][0]["text"], "Checking.");
    assert_eq!(output[1]["type"], "function_call");
    assert_eq!(output[1]["name"], "lookup");
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn unfinished_live_tool_call_fails_without_publishing_arguments() {
    let (tokenizer, root) = test_tokenizer();
    let (engine_events, source) = mpsc::channel(4096);
    let request = make_request(json!({
        "reasoning": {"effort": "none"},
        "tools": [{"type":"function","name":"lookup"}]
    }));
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    let ids = tokenizer
        .encode("<tool_call><function=lookup><parameter=city>Os", false)
        .unwrap();
    feed_tokens(&engine_events, &ids).await;
    let finished = done(ids.len() as u64, 5, Finish::Length);
    let events = finish_stream(engine_events, &mut body, finished).await;
    let kinds = events
        .iter()
        .map(|event| event["type"].clone())
        .collect::<Vec<_>>();
    assert_eq!(kinds.last(), Some(&json!("response.failed")));
    assert!(!kinds.contains(&json!("response.function_call_arguments.delta")));
    fs::remove_dir_all(root).unwrap();
}

fn assert_no_argument_deltas(events: &[Value]) {
    assert!(
        !events
            .iter()
            .any(|event| event["type"] == "response.function_call_arguments.delta")
    );
}

#[tokio::test]
async fn live_tool_stream_rejects_schema_violation_before_call_events() {
    let (tokenizer, root) = test_tokenizer();
    let (engine_events, source) = mpsc::channel(4096);
    let parameters = json!({
        "type":"object","properties":{"days":{"type":"integer"}},
        "required":["days"],"additionalProperties":false
    });
    let request = make_request(json!({
        "reasoning": {"effort": "none"},
        "tools": [{"type":"function","name":"lookup","parameters":parameters}]
    }));
    assert!(validate_live_subset(&request).is_ok());
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    let text =
        "<tool_call><function=lookup><parameter=days>wrong</parameter></function></tool_call>";
    let ids = tokenizer.encode(text, false).unwrap();
    feed_tokens(&engine_events, &ids).await;
    let finished = done(ids.len() as u64, 5, Finish::Stop);
    let events = finish_stream(engine_events, &mut body, finished).await;
    assert_eq!(events.last().unwrap()["type"], "response.failed");
    let message = events.last().unwrap()["response"]["error"]["message"]
        .as_str()
        .unwrap();
    assert!(message.contains("violate schema"));
    assert_no_argument_deltas(&events);
    fs::remove_dir_all(root).unwrap();
}
