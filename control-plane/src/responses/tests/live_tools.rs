//! Live tool-call streaming: validated calls before done, unfinished calls and schema violations.

use super::super::*;
use super::fixtures::{make_request, parse_sse, test_tokenizer};
use crate::responses::StreamEnv as Env;
use crate::wire::Done;
use http_body_util::BodyExt;
use std::fs;
use tokio::sync::mpsc;

#[tokio::test]
async fn live_tool_stream_emits_validated_call_before_done() {
    let (tokenizer, root) = test_tokenizer();
    let (engine_events, source) = mpsc::channel(4096);
    let request = make_request(json!({
        "reasoning": {"effort": "none"},
        "tools": [{"type":"function","name":"lookup","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},
            "required":["city"],"additionalProperties":false
        }}]
    }));
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    let first = "Checking.\n<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
    let ids = tokenizer.encode(first, false).unwrap();
    for id in &ids {
        engine_events.send(Ok(Event::Token(*id))).await.unwrap();
    }
    let mut events = Vec::new();
    loop {
        let frame = tokio::time::timeout(std::time::Duration::from_secs(2), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        let event = parse_sse(&frame);
        let done = event["type"] == "response.function_call_arguments.done";
        events.push(event);
        if done {
            break;
        }
    }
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
    let call = events.last().unwrap();
    assert_eq!(call["arguments"], "{\"city\":\"Oslo\"}");
    engine_events
        .send(Ok(Event::Done(Done {
            generated: ids.len() as u64,
            prompt_tokens: 5,
            prompt_ms: 1.0,
            decode_ms: 2.0,
            finish: Finish::Stop,
            drafts_accepted: None,
            drafts_offered: None,
            reused: None,
            expert_hits: None,
            expert_lookups: None,
        })))
        .await
        .unwrap();
    drop(engine_events);
    while let Some(frame) = body.frame().await {
        events.push(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
    }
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
    for id in &ids {
        engine_events.send(Ok(Event::Token(*id))).await.unwrap();
    }
    engine_events
        .send(Ok(Event::Done(Done {
            generated: ids.len() as u64,
            prompt_tokens: 5,
            prompt_ms: 1.0,
            decode_ms: 2.0,
            finish: Finish::Length,
            drafts_accepted: None,
            drafts_offered: None,
            reused: None,
            expert_hits: None,
            expert_lookups: None,
        })))
        .await
        .unwrap();
    drop(engine_events);
    let mut kinds = Vec::new();
    while let Some(frame) = body.frame().await {
        kinds.push(parse_sse(&frame.unwrap().into_data().unwrap())["type"].clone());
    }
    assert_eq!(kinds.last(), Some(&json!("response.failed")));
    assert!(!kinds.contains(&json!("response.function_call_arguments.delta")));
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn live_tool_stream_rejects_schema_violation_before_call_events() {
    let (tokenizer, root) = test_tokenizer();
    let (engine_events, source) = mpsc::channel(4096);
    let request = make_request(json!({
        "reasoning": {"effort": "none"},
        "tools": [{"type":"function","name":"lookup","parameters":{
            "type":"object","properties":{"days":{"type":"integer"}},
            "required":["days"],"additionalProperties":false
        }}]
    }));
    assert!(validate_live_subset(&request).is_ok());
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    let text =
        "<tool_call><function=lookup><parameter=days>wrong</parameter></function></tool_call>";
    let ids = tokenizer.encode(text, false).unwrap();
    for id in &ids {
        engine_events.send(Ok(Event::Token(*id))).await.unwrap();
    }
    engine_events
        .send(Ok(Event::Done(Done {
            generated: ids.len() as u64,
            prompt_tokens: 5,
            prompt_ms: 1.0,
            decode_ms: 2.0,
            finish: Finish::Stop,
            drafts_accepted: None,
            drafts_offered: None,
            reused: None,
            expert_hits: None,
            expert_lookups: None,
        })))
        .await
        .unwrap();
    drop(engine_events);
    let mut events = Vec::new();
    while let Some(frame) = body.frame().await {
        events.push(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    assert_eq!(events.last().unwrap()["type"], "response.failed");
    assert!(
        events.last().unwrap()["response"]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("violate schema")
    );
    assert!(
        !events
            .iter()
            .any(|event| event["type"] == "response.function_call_arguments.delta")
    );
    fs::remove_dir_all(root).unwrap();
}
