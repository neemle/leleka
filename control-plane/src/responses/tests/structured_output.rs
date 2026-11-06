//! Structured output on live routes.

use super::super::*;
use super::fixtures::{make_request, parse_sse, test_tokenizer};
use crate::adapters::ChannelEngine;
use crate::responses::StreamEnv as Env;
use crate::wire::Done;
use axum::body::to_bytes;
use axum::extract::State;
use http_body_util::BodyExt;
use std::fs;
use tokio::sync::mpsc;

#[tokio::test]
async fn structured_live_routes_validate_text_and_preserve_tools_and_length() {
    let tool_xml = "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
    for stream in [false, true] {
        for (output, finish, expected) in [
            ("{\"ok\":true}", Finish::Stop, "completed"),
            ("{\"ok\":1}", Finish::Stop, "failed"),
            ("not JSON", Finish::Stop, "failed"),
            ("{\"ok\":", Finish::Length, "incomplete"),
            (tool_xml, Finish::Stop, "completed"),
        ] {
            let (tokenizer, root) = test_tokenizer();
            let (commands, mut received) = mpsc::channel::<GenerationCommand>(1);
            let mut state = AppState::default();
            state.engine.worker.write().await.state = WorkerState::Ready;
            state.model.tokenizer = Some(tokenizer.clone());
            state.engine.client = Some(ChannelEngine::shared(commands));
            let worker = tokio::spawn(async move {
                let command = received.recv().await.unwrap();
                let prompt = tokenizer.decode(&command.request.token_ids).unwrap();
                assert!(prompt.contains("JSON Schema:"));
                assert!(prompt.contains("\"required\":[\"ok\"]"));
                let ids = tokenizer.encode(output, false).unwrap();
                let generated = ids.len() as u64;
                let mut events = ids.into_iter().map(Event::Token).collect::<Vec<_>>();
                events.push(Event::Done(Done {
                    generated,
                    prompt_tokens: command.request.token_ids.len() as u64,
                    prompt_ms: 1.0,
                    decode_ms: 2.0,
                    finish,
                    drafts_accepted: None,
                    drafts_offered: None,
                    reused: None,
                    expert_hits: None,
                    expert_lookups: None,
                }));
                match command.result {
                    GenerationResult::Finished => panic!("fixture received finished command"),
                    GenerationResult::Buffered(sender) => {
                        sender.send(Ok(events)).unwrap();
                    }
                    GenerationResult::Streaming(sender) => {
                        for event in events {
                            sender.send(Ok(event)).await.unwrap();
                        }
                    }
                }
            });
            let response = create(State(state.clone()), Ok(Json(json!({
                "model":"strata-local", "input":"Provide the result", "stream":stream,
                "reasoning":{"effort":"none"},
                "text":{"format":{"type":"json_schema","name":"result","strict":true,
                    "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}},
                "tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]
            })))).await;
            let final_response = if stream {
                assert_eq!(response.status(), StatusCode::OK);
                let mut body = response.into_body();
                let mut events = Vec::new();
                while let Some(frame) = body.frame().await {
                    events.push(parse_sse(&frame.unwrap().into_data().unwrap()));
                }
                for (index, event) in events.iter().enumerate() {
                    assert_eq!(event["sequence_number"], index);
                }
                assert_eq!(
                    events.last().unwrap()["type"],
                    format!("response.{expected}")
                );
                if expected == "failed" {
                    assert_eq!(
                        events.len(),
                        3,
                        "invalid output must not publish text or tools"
                    );
                }
                events.last().unwrap()["response"].clone()
            } else {
                assert_eq!(
                    response.status(),
                    if expected == "failed" {
                        StatusCode::BAD_GATEWAY
                    } else {
                        StatusCode::OK
                    }
                );
                serde_json::from_slice::<Value>(
                    &to_bytes(response.into_body(), usize::MAX).await.unwrap(),
                )
                .unwrap()
            };
            if expected != "failed" {
                assert_eq!(final_response["status"], expected);
                if output == tool_xml {
                    assert_eq!(final_response["output"][0]["type"], "function_call");
                    assert_eq!(
                        serde_json::from_str::<Value>(
                            final_response["output"][0]["arguments"].as_str().unwrap()
                        )
                        .unwrap(),
                        json!({"city":"Oslo"})
                    );
                } else {
                    assert_eq!(final_response["output"][0]["content"][0]["text"], output);
                }
                assert!(
                    state
                        .services
                        .responses
                        .transcript(final_response["id"].as_str().unwrap(), "strata-local")
                        .await
                        .is_some()
                );
            } else {
                assert!(state.services.responses.count().await == 0);
            }
            worker.await.unwrap();
            fs::remove_dir_all(root).unwrap();
        }
    }
}

#[tokio::test]
async fn structured_stream_waits_for_done_before_publishing_json() {
    let (tokenizer, root) = test_tokenizer();
    let (sender, source) = mpsc::channel(32);
    let request = make_request(
        json!({"reasoning":{"effort":"none"},"text":{"format":{"type":"json_object"}}}),
    );
    assert!(
        render_request_prompt(&request)
            .unwrap()
            .contains("exactly one JSON object")
    );
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    for _ in 0..2 {
        body.frame().await.unwrap().unwrap();
    }
    for id in tokenizer.encode("{\"ok\":true}", false).unwrap() {
        sender.send(Ok(Event::Token(id))).await.unwrap();
    }
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(25), body.frame())
            .await
            .is_err()
    );
    sender
        .send(Ok(Event::Done(Done {
            generated: 11,
            prompt_tokens: 8,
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
    drop(sender);
    let mut last = None;
    while let Some(frame) = body.frame().await {
        last = Some(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    assert_eq!(last.unwrap()["type"], "response.completed");
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn invalid_structured_schema_is_rejected_before_worker_admission() {
    for schema in [
        json!({"type":"object","$ref":"https://example.invalid/schema"}),
        json!({"type":"object","properties":{"x":{"type":"invalid"}}}),
    ] {
        let response=create(State(AppState::default()),Ok(Json(json!({"model":"strata-local","input":"Hello","text":{"format":{"type":"json_schema","name":"result","schema":schema}}})))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
