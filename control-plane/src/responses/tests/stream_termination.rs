//! How a live stream ends: worker error, client disconnect, token budget and partial UTF-8.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer};
use super::live::{done, drain_sse, finish_stream};
use crate::responses::StreamEnv as Env;
use http_body_util::BodyExt;
use leleka_gateway_domain::output::{LivePlan, OutputEvent};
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
    let events = drain_sse(&mut body).await;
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

/// The request of one disconnect mode: 0 plain text, 1 with tools, 2 structured output, 3 with reasoning.
fn disconnect_request(mode: u32) -> CreateRequest {
    let mut value = json!({"reasoning": {"effort": "none"}});
    if mode == 1 {
        let parameters = json!({"type": "object", "properties": {}});
        value["tools"] = json!([{"type": "function", "name": "lookup", "parameters": parameters}]);
    }
    if mode == 2 {
        value["text"] = json!({"format":{"type":"json_object"}});
    }
    if mode == 3 {
        value["reasoning"] = json!({"effort":"low"});
    }
    make_request(value)
}

#[tokio::test]
async fn disconnected_sse_cancels_idle_text_and_tool_sources() {
    for mode in 0..4 {
        let (tokenizer, root) = test_tokenizer();
        let (engine_events, source) = mpsc::channel(2);
        let request = disconnect_request(mode);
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
    let events = finish_stream(engine_events, &mut body, done(1, 4, Finish::Length)).await;
    let last = events.last().unwrap();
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
    let (tokenizer, root) = test_tokenizer();
    let plan = LivePlan {
        tools: None,
        recovery: false,
        keep_raw: false,
    };
    let mut decoder = tokenizer.live_decoder(plan).unwrap();
    let texts = |events: Vec<OutputEvent>| -> Vec<String> {
        events
            .into_iter()
            .filter_map(|event| match event {
                OutputEvent::Text(text) => Some(text),
                _ => None,
            })
            .collect()
    };
    // the euro sign is three byte tokens: nothing is published before the third
    assert!(texts(decoder.push(0xe2).unwrap()).is_empty());
    assert!(texts(decoder.push(0x82).unwrap()).is_empty());
    assert_eq!(texts(decoder.push(0xac).unwrap()), ["\u{20ac}"]);
    // a character still cut when the generation ends becomes the replacement character
    assert!(texts(decoder.push(0xf0).unwrap()).is_empty());
    assert!(texts(decoder.push(0x9f).unwrap()).is_empty());
    assert_eq!(texts(decoder.finish(Finish::Length).unwrap()), ["\u{fffd}"]);
    fs::remove_dir_all(root).unwrap();
}
