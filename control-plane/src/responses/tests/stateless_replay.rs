//! Stateless and stored replay of function results into the next prompt.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer, usage};
use crate::adapters::ChannelEngine;
use crate::wire::Done;
use axum::body::to_bytes;
use axum::extract::State;
use std::fs;
use tokio::sync::mpsc;

#[test]
fn replay_preserves_text_and_tool_arguments_and_terminates() {
    let request = make_request(json!({"tools": [{"type": "function", "name": "lookup"}]}));
    let trace = ResponseTrace::build(
        &request,
        &[
            OutputItem::Text {
                deltas: vec!["Hello".into(), " there".into()],
            },
            OutputItem::FunctionCall {
                name: "lookup".into(),
                call_id: "call_1".into(),
                argument_deltas: vec!["{\"x\":".into(), "1}".into()],
            },
        ],
        usage(),
        "resp_test",
        1,
        2,
    )
    .unwrap();
    assert_eq!(trace.response["status"], "completed");
    assert_eq!(trace.response["usage"]["total_tokens"], 10);
    assert_eq!(
        trace.response["output"][0]["content"][0]["text"],
        "Hello there"
    );
    assert_eq!(trace.response["output"][1]["arguments"], "{\"x\":1}");
    for (index, event) in trace.events.iter().enumerate() {
        assert_eq!(event["sequence_number"], json!(index));
    }
    assert_eq!(trace.events.first().unwrap()["type"], "response.created");
    assert_eq!(trace.events.last().unwrap()["type"], "response.completed");
    let frames = trace.sse_frames();
    assert_eq!(frames.len(), trace.events.len());
    assert!(
        frames
            .last()
            .unwrap()
            .starts_with("event: response.completed\ndata: ")
    );
    assert!(frames.iter().all(|frame| frame.ends_with("\n\n")));
}

#[test]
fn stateless_function_result_replay_keeps_call_ids_and_text() {
    let request = make_request(json!({
        "reasoning":{"effort":"none"},
        "input": [
            {"role":"user","content":[{"type":"input_text","text":"Weather in Oslo?"}]},
            {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{\"city\":\"Oslo\",\"days\":2}"},
            {"type":"function_call_output","call_id":"call_1","output":"{\"temp\":3}"}
        ],
        "tools": [{"type":"function","name":"lookup"}]
    }));
    let prompt = render_request_prompt(&request).unwrap();
    assert!(prompt.contains("<function=lookup>"));
    assert!(prompt.contains("<parameter=city>\nOslo\n</parameter>"));
    assert!(prompt.contains("<parameter=days>\n2\n</parameter>"));
    assert!(prompt.contains("<tool_response>\n{\"temp\":3}\n</tool_response>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    let missing = make_request(json!({"input":[
        {"role":"user","content":"Weather?"},
        {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"},
        {"type":"function_call_output","call_id":"wrong","output":"x"}
    ]}));
    assert!(
        render_request_prompt(&missing)
            .unwrap_err()
            .contains("call_id")
    );
}

#[tokio::test]
async fn endpoint_accepts_stateless_function_result_replay() {
    let (tokenizer, root) = test_tokenizer();
    let (commands, mut received) = mpsc::channel(1);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(tokenizer.clone());
    state.engine.client = Some(ChannelEngine::shared(commands));
    let worker = tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        let prompt = tokenizer.decode(&command.request.token_ids).unwrap();
        assert!(prompt.contains("<function=lookup>"));
        assert!(prompt.contains("<tool_response>\n3°C\n</tool_response>"));
        let prompt_tokens = command.request.token_ids.len() as u64;
        let GenerationResult::Buffered(result) = command.result else {
            panic!("expected buffered generation");
        };
        result
            .send(Ok(vec![
                Event::Token(79),
                Event::Token(75),
                Event::Done(Done {
                    generated: 2,
                    prompt_tokens,
                    prompt_ms: 1.0,
                    decode_ms: 2.0,
                    finish: Finish::Stop,
                    drafts_accepted: None,
                    drafts_offered: None,
                    reused: None,
                    expert_hits: None,
                    expert_lookups: None,
                }),
            ]))
            .unwrap();
    });
    let response = create(
        State(state),
        Ok(Json(json!({
            "model":"strata-local", "reasoning":{"effort":"none"},
            "input":[
                {"role":"user","content":"Weather?"},
                {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"},
                {"type":"function_call_output","call_id":"call_1","output":"3°C"}
            ]
        }))),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["output"][0]["content"][0]["text"], "OK");
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn stored_response_id_replays_function_and_custom_calls_into_next_prompt() {
    for custom in [false, true] {
        let (tokenizer, root) = test_tokenizer();
        let (commands, mut received) = mpsc::channel(1);
        let mut state = AppState::default();
        state.engine.worker.write().await.state = WorkerState::Ready;
        state.model.tokenizer = Some(tokenizer.clone());
        state.engine.client = Some(ChannelEngine::shared(commands));
        let worker = tokio::spawn(async move {
            for turn in 0..2 {
                let command = received.recv().await.unwrap();
                let prompt = tokenizer.decode(&command.request.token_ids).unwrap();
                if turn == 1 {
                    assert!(prompt.contains("Weather in Oslo?"));
                    assert!(prompt.contains("<function=lookup>"));
                    assert!(prompt.contains("<tool_response>\n3°C\n</tool_response>"));
                }
                let prompt_tokens = command.request.token_ids.len() as u64;
                let output = if turn == 0 && custom {
                    "<tool_call>\n<function=lookup>\n<parameter=input>\nOslo\n</parameter>\n</function>\n</tool_call>"
                } else if turn == 0 {
                    "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
                } else {
                    "3°C"
                };
                let ids = tokenizer.encode(output, false).unwrap();
                let generated = ids.len() as u64;
                let GenerationResult::Buffered(result) = command.result else {
                    panic!("expected buffered generation");
                };
                let mut events = ids.into_iter().map(Event::Token).collect::<Vec<_>>();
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
                result.send(Ok(events)).unwrap();
            }
        });
        let response = create(State(state.clone()), Ok(Json(json!({
        "model":"strata-local", "reasoning":{"effort":"none"},
        "input":"Weather in Oslo?",
        "tools":[if custom { json!({"type":"custom","name":"lookup"}) } else { json!({"type":"function","name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}) }]
    })))).await;
        assert_eq!(response.status(), StatusCode::OK);
        let first: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(first["store"], true);
        assert_eq!(
            first["output"][0]["type"],
            if custom {
                "custom_tool_call"
            } else {
                "function_call"
            }
        );
        if custom {
            assert_eq!(first["output"][0]["input"], "Oslo");
        }
        let id = first["id"].as_str().unwrap();
        let call_id = first["output"][0]["call_id"].as_str().unwrap();
        let response = create(
        State(state.clone()),
        Ok(Json(json!({
            "model":"strata-local", "reasoning":{"effort":"none"},
            "previous_response_id":id, "store":true,
            "input":[{"type":if custom { "custom_tool_call_output" } else { "function_call_output" },"call_id":call_id,"output":"3°C"}]
        }))),
    )
    .await;
        assert_eq!(response.status(), StatusCode::OK);
        let second: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(second["previous_response_id"], id);
        assert_eq!(second["output"][0]["content"][0]["text"], "3°C");
        let missing = create(
            State(state),
            Ok(Json(json!({
                "model":"strata-local", "reasoning":{"effort":"none"},
                "previous_response_id":"resp_missing", "input":"next"
            }))),
        )
        .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        worker.await.unwrap();
        fs::remove_dir_all(root).unwrap();
    }
}
