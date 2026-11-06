//! Live endpoint: typed tool arguments in JSON and SSE and the order of a streamed answer.

use super::super::*;
use super::fixtures::{parse_sse, test_tokenizer};
use crate::adapters::ChannelEngine;
use crate::wire::Done;
use axum::body::to_bytes;
use axum::extract::State;
use http_body_util::BodyExt;
use std::fs;
use tokio::sync::mpsc;

#[tokio::test]
async fn nonstreaming_tool_call_keeps_typed_arguments() {
    let (tokenizer, root) = test_tokenizer();
    let output = "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>";
    let output_ids = tokenizer.encode(output, false).unwrap();
    let (commands, mut received) = mpsc::channel(1);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(tokenizer.clone());
    state.engine.client = Some(ChannelEngine::shared(commands));
    let worker = tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        let prompt = tokenizer.decode(&command.request.token_ids).unwrap();
        assert!(prompt.contains("# Tools"));
        assert!(prompt.contains("lookup"));
        let prompt_tokens = command.request.token_ids.len() as u64;
        let generated = output_ids.len() as u64;
        let mut events = output_ids.into_iter().map(Event::Token).collect::<Vec<_>>();
        events.push(Event::Done(Done {
            generated,
            prompt_tokens,
            prompt_ms: 1.0,
            decode_ms: 2.0,
            finish: Finish::Stop,
            drafts_accepted: None,
            drafts_offered: None,
            reused: None,
            expert_hits: None,
            expert_lookups: None,
        }));
        let GenerationResult::Buffered(result) = command.result else {
            panic!("expected buffered generation");
        };
        result.send(Ok(events)).unwrap();
    });
    let response = create(State(state), Ok(Json(json!({
        "model": "strata-local", "input": "Weather?", "reasoning": {"effort": "none"},
        "tools": [{"type":"function","name":"lookup","description":"Check weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}
        }}]
    })))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["output"][0]["type"], "function_call");
    assert_eq!(response["output"][0]["name"], "lookup");
    let args: Value =
        serde_json::from_str(response["output"][0]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city":"Oslo","days":2}));
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn nullable_tool_arguments_agree_across_json_and_live_sse() {
    for stream in [false, true] {
        for thinking in [false, true] {
            for valid in [false, true] {
                let (tokenizer, root) = test_tokenizer();
                let (commands, mut received) = mpsc::channel::<GenerationCommand>(1);
                let mut state = AppState::default();
                state.engine.worker.write().await.state = WorkerState::Ready;
                state.model.tokenizer = Some(tokenizer.clone());
                state.engine.client = Some(ChannelEngine::shared(commands));
                let output = format!(
                    "{}<tool_call><function=lookup><parameter=id>123</parameter><parameter=empty>null</parameter><parameter=quoted>\"123\"</parameter><parameter=days>2</parameter></function></tool_call>",
                    if thinking { "Think.</think>\n\n" } else { "" }
                );
                let mut payload = json!({
                    "model":"strata-local", "input":"Lookup", "stream":stream,
                    "reasoning":{"effort":if thinking { "low" } else { "none" }},
                    "tools":[{"type":"function","name":"lookup","parameters":{
                        "type":"object","properties":{
                            "id":{"type":["string","null"],"enum":[if valid { "123" } else { "456" },null]},
                            "empty":{"type":["string","null"]},
                            "quoted":{"type":["string","null"]},
                            "days":{"type":"integer"}
                        },"required":["id","empty","quoted","days"],"additionalProperties":false
                    }}],"store":false
                });
                // Streaming is transport only; neither mode rewrites the schema/prompt.
                payload["stream"] = json!(false);
                let expected_prompt =
                    render_request_prompt(&serde_json::from_value(payload.clone()).unwrap())
                        .unwrap();
                payload["stream"] = json!(stream);
                let worker = tokio::spawn(async move {
                    let command = received.recv().await.unwrap();
                    assert_eq!(
                        tokenizer.decode(&command.request.token_ids).unwrap(),
                        expected_prompt
                    );
                    let ids = tokenizer.encode(&output, false).unwrap();
                    let generated = ids.len() as u64;
                    let mut events = ids.into_iter().map(Event::Token).collect::<Vec<_>>();
                    events.push(Event::Done(Done {
                        generated,
                        prompt_tokens: command.request.token_ids.len() as u64,
                        prompt_ms: 1.0,
                        decode_ms: 2.0,
                        finish: Finish::Stop,
                        drafts_accepted: None,
                        drafts_offered: None,
                        reused: None,
                        expert_hits: None,
                        expert_lookups: None,
                    }));
                    match command.result {
                        GenerationResult::Buffered(sender) => {
                            sender.send(Ok(events)).unwrap();
                        }
                        GenerationResult::Streaming(sender) => {
                            for event in events {
                                // Early validation failure may close the generation receiver.
                                if sender.send(Ok(event)).await.is_err() {
                                    break;
                                }
                            }
                        }
                        GenerationResult::Finished => panic!("unexpected finished command"),
                    }
                });
                let response = create(State(state), Ok(Json(payload))).await;
                // JSON objects keep the order the model wrote them in (serde_json preserve_order, which the
                // Harmony renderer needs for schema property order).
                let expected_args = r#"{"id":"123","empty":null,"quoted":"\"123\"","days":2}"#;
                let final_response = if stream {
                    assert_eq!(response.status(), StatusCode::OK);
                    let mut body = response.into_body();
                    let mut events = Vec::new();
                    while let Some(frame) = body.frame().await {
                        events.push(parse_sse(&frame.unwrap().into_data().unwrap()));
                    }
                    for (n, event) in events.iter().enumerate() {
                        assert_eq!(event["sequence_number"], n);
                    }
                    let terminal = if valid {
                        "response.completed"
                    } else {
                        "response.failed"
                    };
                    assert_eq!(events.last().unwrap()["type"], terminal);
                    assert_eq!(events.iter().filter(|e| e["type"] == terminal).count(), 1);
                    let calls = events
                        .iter()
                        .filter(|e| e["type"] == "response.function_call_arguments.done")
                        .collect::<Vec<_>>();
                    if valid {
                        assert_eq!(calls.len(), 1);
                        assert_eq!(calls[0]["arguments"], expected_args);
                    } else {
                        assert!(calls.is_empty());
                        assert!(
                            !events
                                .iter()
                                .any(|e| e["type"] == "response.function_call_arguments.delta"
                                    || (e["type"] == "response.output_item.added"
                                        && e["item"]["type"] == "function_call"))
                        );
                    }
                    events.last().unwrap()["response"].clone()
                } else {
                    assert_eq!(
                        response.status(),
                        if valid {
                            StatusCode::OK
                        } else {
                            StatusCode::BAD_GATEWAY
                        }
                    );
                    serde_json::from_slice::<Value>(
                        &to_bytes(response.into_body(), usize::MAX).await.unwrap(),
                    )
                    .unwrap()
                };
                if valid {
                    let calls = final_response["output"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|i| i["type"] == "function_call")
                        .collect::<Vec<_>>();
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0]["arguments"], expected_args);
                }
                worker.await.unwrap();
                fs::remove_dir_all(root).unwrap();
            }
        }
    }
}

#[tokio::test]
async fn streaming_endpoint_sends_text_before_done_and_finishes_in_order() {
    let (tokenizer, root) = test_tokenizer();
    let (commands, mut received) = mpsc::channel(1);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(tokenizer);
    state.engine.client = Some(ChannelEngine::shared(commands));
    let response = create(
        State(state.clone()),
        Ok(Json(json!({
            "model": "strata-local", "input": "Hello", "stream": true,
            "reasoning": {"effort": "none"}
        }))),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let command = received.recv().await.unwrap();
    let prompt_tokens = command.request.token_ids.len() as u64;
    let GenerationResult::Streaming(engine_events) = command.result else {
        panic!("expected streaming generation");
    };
    let mut body = response.into_body();
    let mut observed = Vec::new();
    for _ in 0..4 {
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        observed.push(parse_sse(&frame));
    }
    engine_events.send(Ok(Event::Token(79))).await.unwrap();
    let early = tokio::time::timeout(std::time::Duration::from_secs(1), body.frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .into_data()
        .unwrap();
    let early = parse_sse(&early);
    assert_eq!(early["type"], "response.output_text.delta");
    assert_eq!(early["delta"], "O");
    observed.push(early);
    engine_events.send(Ok(Event::Token(75))).await.unwrap();
    engine_events
        .send(Ok(Event::Done(Done {
            generated: 2,
            prompt_tokens,
            prompt_ms: 1.0,
            decode_ms: 2.0,
            finish: Finish::Stop,
            drafts_accepted: None,
            drafts_offered: None,
            reused: Some(0),
            expert_hits: None,
            expert_lookups: None,
        })))
        .await
        .unwrap();
    drop(engine_events);
    while let Some(frame) = body.frame().await {
        observed.push(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    for (index, event) in observed.iter().enumerate() {
        assert_eq!(event["sequence_number"], json!(index));
    }
    assert_eq!(observed.first().unwrap()["type"], "response.created");
    let final_event = observed.last().unwrap();
    assert_eq!(final_event["type"], "response.completed");
    assert_eq!(
        final_event["response"]["output"][0]["content"][0]["text"],
        "OK"
    );
    assert!(
        state
            .services
            .responses
            .transcript(
                final_event["response"]["id"].as_str().unwrap(),
                "strata-local"
            )
            .await
            .is_some()
    );
    fs::remove_dir_all(root).unwrap();
}
