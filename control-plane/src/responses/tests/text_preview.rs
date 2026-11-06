//! The text preview endpoint and its truthful unavailable answers.

use super::super::*;
use super::fixtures::test_tokenizer;
use crate::adapters::ChannelEngine;
use crate::wire::Done;
use axum::body::to_bytes;
use axum::extract::State;
use std::fs;
use tokio::sync::mpsc;

#[tokio::test]
async fn endpoint_reports_unavailable_and_missing_adapter_truthfully() {
    let state = AppState::default();
    let payload = json!({"model": "strata-local", "input": "Hello"});
    let response = create(State(state.clone()), Ok(Json(payload.clone()))).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap()["error"]["code"],
        "worker_not_ready"
    );

    state.engine.worker.write().await.state = WorkerState::Ready;
    let response = create(State(state.clone()), Ok(Json(payload))).await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap()["error"]["code"],
        "inference_adapter_missing"
    );

    let response = create(
        State(state),
        Ok(Json(json!({"model": "", "input": "Hello"}))),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn text_preview_encodes_prompt_and_returns_live_worker_tokens() {
    let (tokenizer, root) = test_tokenizer();
    let (sender, mut receiver) = mpsc::channel(1);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(tokenizer);
    state.engine.client = Some(ChannelEngine::shared(sender));
    let expected_prompt = prompt::render(
        &[Message {
            role: Role::User,
            content: "Hello",
            reasoning: None,
            parts: None,
        }],
        Effort::None,
    )
    .unwrap();
    let expected_ids = state
        .model
        .tokenizer
        .as_ref()
        .unwrap()
        .encode(&expected_prompt, true)
        .unwrap();
    let worker = tokio::spawn(async move {
        let command: GenerationCommand = receiver.recv().await.unwrap();
        assert_eq!(command.request.token_ids, expected_ids);
        let prompt_tokens = command.request.token_ids.len() as u64;
        let GenerationResult::Buffered(result) = command.result else {
            panic!("expected buffered generation");
        };
        result
            .send(Ok(vec![
                Event::Token(79),
                Event::Token(75),
                Event::Token(257),
                Event::Done(Done {
                    generated: 3,
                    prompt_tokens,
                    prompt_ms: 1.0,
                    decode_ms: 2.0,
                    finish: Finish::Stop,
                    drafts_accepted: None,
                    drafts_offered: None,
                    reused: Some(0),
                    expert_hits: None,
                    expert_lookups: None,
                }),
            ]))
            .unwrap();
    });
    let response = create(
        State(state.clone()),
        Ok(Json(json!({
            "model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}
        }))),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["status"], "completed");
    assert_eq!(response["output"][0]["content"][0]["text"], "OK");
    assert_eq!(response["usage"]["output_tokens"], 3);
    assert!(
        state
            .services
            .responses
            .transcript(response["id"].as_str().unwrap(), "strata-local")
            .await
            .is_some()
    );
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}
