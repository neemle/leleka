//! The text preview endpoint and its truthful unavailable answers.

use super::super::*;
use super::fixtures::test_tokenizer;
use super::live::{done, read_json, ready_state};
use crate::wire::Done;
use axum::body::to_bytes;
use axum::extract::State;
use std::fs;

async fn error_code(response: Response) -> Value {
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice::<Value>(&body).unwrap()["error"]["code"].clone()
}

#[tokio::test]
async fn endpoint_reports_unavailable_and_missing_adapter_truthfully() {
    let state = AppState::default();
    let payload = json!({"model": "strata-local", "input": "Hello"});
    let response = create(State(state.clone()), Ok(Json(payload.clone()))).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(error_code(response).await, "worker_not_ready");

    state.engine.worker.write().await.state = WorkerState::Ready;
    let response = create(State(state.clone()), Ok(Json(payload))).await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(error_code(response).await, "inference_adapter_missing");

    let response = create(
        State(state),
        Ok(Json(json!({"model": "", "input": "Hello"}))),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// The token ids the worker must receive for the "Hello" request with reasoning off.
fn hello_prompt_ids(state: &AppState) -> Vec<u32> {
    let prompt = prompt::render(
        &[Message {
            role: Role::User,
            content: "Hello",
            reasoning: None,
            parts: None,
        }],
        Effort::None,
    )
    .unwrap();
    let tokenizer = state.model.tokenizer.as_ref().unwrap();
    tokenizer.encode(&prompt, true).unwrap()
}

/// A worker that checks the prompt ids of its one command and answers "OK" then the end-of-turn token.
fn spawn_ok_worker(
    mut receiver: tokio::sync::mpsc::Receiver<GenerationCommand>,
    expected_ids: Vec<u32>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let command: GenerationCommand = receiver.recv().await.unwrap();
        assert_eq!(command.request.token_ids, expected_ids);
        let prompt_tokens = command.request.token_ids.len() as u64;
        let GenerationResult::Buffered(result) = command.result else {
            panic!("expected buffered generation");
        };
        let finished = Done {
            reused: Some(0),
            ..done(3, prompt_tokens, Finish::Stop)
        };
        let events = vec![
            Event::Token(79),
            Event::Token(75),
            Event::Token(257),
            Event::Done(finished),
        ];
        result.send(Ok(events)).unwrap();
    })
}

#[tokio::test]
async fn text_preview_encodes_prompt_and_returns_live_worker_tokens() {
    let (tokenizer, root) = test_tokenizer();
    let (state, receiver) = ready_state(&tokenizer).await;
    let worker = spawn_ok_worker(receiver, hello_prompt_ids(&state));
    let payload =
        json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}});
    let response = create(State(state.clone()), Ok(Json(payload))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let response = read_json(response).await;
    assert_eq!(response["status"], "completed");
    assert_eq!(response["output"][0]["content"][0]["text"], "OK");
    assert_eq!(response["usage"]["output_tokens"], 3);
    let id = response["id"].as_str().unwrap();
    assert!(
        state
            .services
            .responses
            .transcript(id, "strata-local")
            .await
            .is_some()
    );
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}
