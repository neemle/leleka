//! How a live stream ends: worker error, client disconnect, token budget and partial UTF-8.

use super::super::*;
use super::fixtures::{make_request, parse_sse, test_tokenizer};
use crate::responses::StreamEnv as Env;
use crate::wire::Done;
use http_body_util::BodyExt;
use std::fs;
use tokio::sync::mpsc;

#[tokio::test]
async fn worker_error_terminates_stream_as_failed() {
    let (tokenizer, root) = test_tokenizer();
    let (engine_events, source) = mpsc::channel(2);
    let request = make_request(json!({"reasoning": {"effort": "none"}}));
    let mut body = stream_live_text(request, tokenizer, source, Env::none()).into_body();
    engine_events
        .send(Err("mock worker failure".to_owned()))
        .await
        .unwrap();
    drop(engine_events);
    let mut events = Vec::new();
    while let Some(frame) = body.frame().await {
        events.push(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    assert_eq!(events.len(), 5);
    assert_eq!(events[4]["type"], "response.failed");
    assert_eq!(events[4]["response"]["status"], "failed");
    assert_eq!(
        events[4]["response"]["error"]["message"],
        "mock worker failure"
    );
    assert_eq!(events[4]["sequence_number"], 4);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn disconnected_sse_cancels_idle_text_and_tool_sources() {
    for mode in 0..4 {
        let with_tools = mode == 1;
        let (tokenizer, root) = test_tokenizer();
        let (engine_events, source) = mpsc::channel(2);
        let mut value = json!({"reasoning": {"effort": "none"}});
        if with_tools {
            value["tools"] = json!([{"type": "function", "name": "lookup",
                "parameters": {"type": "object", "properties": {}}}]);
        }
        if mode == 2 {
            value["text"] = json!({"format":{"type":"json_object"}});
        }
        if mode == 3 {
            value["reasoning"] = json!({"effort":"low"});
        }
        let request = make_request(value);
        let mut body = stream_live_text(request, tokenizer, source, Env::none()).into_body();
        // Read the initial events so the relay reaches its idle source read.
        for _ in 0..if mode == 1 || mode == 2 { 2 } else { 4 } {
            tokio::time::timeout(std::time::Duration::from_secs(1), body.frame())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        }
        tokio::task::yield_now().await;
        drop(body);
        tokio::time::timeout(std::time::Duration::from_secs(1), engine_events.closed())
            .await
            .expect("disconnect must cancel without waiting for another engine token");
        fs::remove_dir_all(root).unwrap();
    }
}

#[tokio::test]
async fn token_budget_terminates_live_stream_as_incomplete() {
    let (tokenizer, root) = test_tokenizer();
    let (engine_events, source) = mpsc::channel(2);
    let request = make_request(json!({"reasoning": {"effort": "none"}}));
    let mut body = stream_live_text(request, tokenizer, source, Env::none()).into_body();
    engine_events.send(Ok(Event::Token(79))).await.unwrap();
    engine_events
        .send(Ok(Event::Done(Done {
            generated: 1,
            prompt_tokens: 4,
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
    let mut last = None;
    while let Some(frame) = body.frame().await {
        last = Some(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    let last = last.unwrap();
    assert_eq!(last["type"], "response.incomplete");
    assert_eq!(
        last["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(last["response"]["output"][0]["content"][0]["text"], "O");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn utf8_deltas_wait_for_complete_character_and_match_lossy_decode() {
    let mut pending = Vec::new();
    pending.extend_from_slice(&[0xe2, 0x82]);
    assert_eq!(drain_utf8(&mut pending, false), "");
    pending.push(0xac);
    assert_eq!(drain_utf8(&mut pending, false), "€");
    pending.extend_from_slice(&[0xf0, 0x9f]);
    assert_eq!(drain_utf8(&mut pending, true), "�");
}
