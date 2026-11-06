//! Live reasoning routes and the replay of reasoning with tool context.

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
async fn live_reasoning_routes_separate_content_usage_tools_and_structured_output() {
    for stream in [false, true] {
        for (answer, finish, expected, structured) in [
            ("Сума.</think>\n\n4", Finish::Stop, "completed", false),
            (
                "Сума.</think>\n\n{\"answer\":4}",
                Finish::Stop,
                "completed",
                true,
            ),
            (
                "Tool.</think>\n\n<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
                Finish::Stop,
                "completed",
                false,
            ),
            (
                "Custom.</think>\n\n<tool_call>\n<function=lookup>\n<parameter=input>\nOslo\n</parameter>\n</function>\n</tool_call>",
                Finish::Stop,
                "completed",
                false,
            ),
            ("Not finished</th", Finish::Length, "incomplete", true),
            ("Missing boundary", Finish::Stop, "failed", false),
        ] {
            let (tokenizer, root) = test_tokenizer();
            let ids = tokenizer.encode(answer, false).unwrap();
            let (commands, mut received) = mpsc::channel::<GenerationCommand>(1);
            let mut state = AppState::default();
            state.engine.worker.write().await.state = WorkerState::Ready;
            state.model.tokenizer = Some(tokenizer.clone());
            state.engine.client = Some(ChannelEngine::shared(commands));
            let worker = tokio::spawn(async move {
                let command = received.recv().await.unwrap();
                assert!(
                    tokenizer
                        .decode(&command.request.token_ids)
                        .unwrap()
                        .ends_with("<think>\n")
                );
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
            let mut payload = json!({"model":"strata-local","input":"Compute","stream":stream,"reasoning":{"effort":"low","summary":"auto"},"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]});
            if answer.starts_with("Custom") {
                payload["tools"] = json!([{"type":"custom","name":"lookup"}]);
            }
            if structured {
                payload["text"] = json!({"format":{"type":"json_object"}});
            }
            let response = create(State(state.clone()), Ok(Json(payload))).await;
            let mut deltas = String::new();
            let final_response = if stream {
                assert_eq!(response.status(), StatusCode::OK);
                let mut body = response.into_body();
                let mut events = Vec::new();
                while let Some(frame) = body.frame().await {
                    let event = parse_sse(&frame.unwrap().into_data().unwrap());
                    if event["type"] == "response.reasoning_text.delta" {
                        deltas.push_str(event["delta"].as_str().unwrap());
                    }
                    events.push(event);
                }
                for (n, event) in events.iter().enumerate() {
                    assert_eq!(event["sequence_number"], n);
                }
                assert_eq!(
                    events.last().unwrap()["type"],
                    format!("response.{expected}")
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|e| matches!(
                            e["type"].as_str(),
                            Some("response.completed" | "response.incomplete" | "response.failed")
                        ))
                        .count(),
                    1
                );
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
                let reasoning = &final_response["output"][0];
                assert_eq!(reasoning["type"], "reasoning");
                assert_eq!(reasoning["summary"], json!([]));
                let thought = answer.split("</think>").next().unwrap();
                assert_eq!(reasoning["content"][0]["text"], thought);
                if stream {
                    assert_eq!(deltas, thought);
                }
                let count = final_response["usage"]["output_tokens_details"]["reasoning_tokens"]
                    .as_u64()
                    .unwrap();
                assert_eq!(
                    count,
                    if finish == Finish::Length {
                        answer.len()
                    } else {
                        thought.len() + 8
                    } as u64
                );
                assert!(count <= final_response["usage"]["output_tokens"].as_u64().unwrap());
                if finish == Finish::Length {
                    assert_eq!(final_response["output"].as_array().unwrap().len(), 1);
                    assert_eq!(reasoning["status"], "incomplete");
                } else if answer.starts_with("Custom") {
                    assert_eq!(final_response["output"][1]["type"], "custom_tool_call");
                    assert_eq!(final_response["output"][1]["input"], "Oslo");
                } else if answer.starts_with("Tool") {
                    assert_eq!(final_response["output"][1]["type"], "function_call");
                } else {
                    assert_eq!(
                        final_response["output"][1]["content"][0]["text"],
                        answer.split("</think>\n\n").nth(1).unwrap()
                    );
                }
            } else {
                assert!(state.services.responses.count().await == 0);
            }
            worker.await.unwrap();
            fs::remove_dir_all(root).unwrap();
        }
    }
}

#[tokio::test]
async fn reasoning_stream_publishes_thought_before_done_and_keeps_final_separate() {
    let (tokenizer, root) = test_tokenizer();
    let (sender, source) = mpsc::channel(128);
    let request = make_request(json!({"reasoning":{"effort":"low"}}));
    let mut body = stream_live_text(request, tokenizer.clone(), source, Env::none()).into_body();
    for _ in 0..4 {
        body.frame().await.unwrap().unwrap();
    }
    sender.send(Ok(Event::Token(65))).await.unwrap();
    let frame = tokio::time::timeout(std::time::Duration::from_secs(1), body.frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let event = parse_sse(&frame.into_data().unwrap());
    assert_eq!(event["type"], "response.reasoning_text.delta");
    assert_eq!(event["delta"], "A");
    for id in tokenizer.encode("</think>\n\n4", false).unwrap() {
        sender.send(Ok(Event::Token(id))).await.unwrap();
    }
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(25), body.frame())
            .await
            .is_err()
    );
    sender
        .send(Ok(Event::Done(Done {
            generated: 12,
            prompt_tokens: 4,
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
    assert_eq!(
        last.unwrap()["response"]["output"][1]["content"][0]["text"],
        "4"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn reasoning_replay_preserves_tool_context_and_rejects_opaque_substitution() {
    let output = json!([
        {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Need the checked code."}]},
        {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"}
    ]);
    let mut history = ResponseHistory::default();
    history
        .insert(
            "resp_checked",
            "strata-local",
            &json!("Check the code"),
            &json!({"id":"resp_checked","model":"strata-local","output":output}),
        )
        .unwrap();
    let mut transcript = history
        .get("resp_checked", "strata-local")
        .unwrap()
        .to_vec();
    transcript.push(json!({"type":"function_call_output","call_id":"call_1","output":"731"}));
    let request = make_request(json!({"input":transcript,"reasoning":{"effort":"low"}}));
    let prompt = render_request_prompt(&request).unwrap();
    assert!(prompt.contains("<think>\nNeed the checked code.\n</think>\n\n<tool_call>"));
    assert!(prompt.contains("<tool_response>\n731\n</tool_response>"));
    let mut invalid = request.clone();
    invalid.input[1] =
        json!({"type":"reasoning","summary":[{"type":"summary_text","text":"short"}]});
    assert!(render_request_prompt(&invalid).is_err());
    invalid.input[1] = json!({"type":"reasoning","content":[],"encrypted_content":"opaque"});
    assert!(render_request_prompt(&invalid).is_err());
    let truncated = make_request(
        json!({"input":[{"role":"user","content":"Check"},{"type":"reasoning","content":[{"type":"reasoning_text","text":"Unfinished"}]},{"role":"user","content":"Continue"}]}),
    );
    // Strata 0.1.50 `ChatTemplate.render` (#843) does not render a completed empty assistant turn, and a reasoning content
    // does not keep one: the unfinished thinking between the two user turns is not part of the prompt. (It was, before the
    // sync to 41cf05a0; `STRATA_KEEP_EMPTY_TURNS=1` restores it in the Original and here.)
    let prompt = render_request_prompt(&truncated).unwrap();
    assert!(!prompt.contains("Unfinished"), "{prompt}");
    assert!(
        prompt
            .contains("<|im_start|>user\nCheck<|im_end|>\n<|im_start|>user\nContinue<|im_end|>\n")
    );
}
