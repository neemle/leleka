//! Fake worker, state and SSE readers shared by the live-route tests.

use super::super::*;
use super::fixtures::parse_sse;
use crate::adapters::ChannelEngine;
use crate::codec::QwenCodec;
use crate::wire::Done;
use axum::body::{Body, to_bytes};
use http_body_util::BodyExt;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// The `DONE` line of a worker with the fixed timings the tests use.
pub(super) fn done(generated: u64, prompt_tokens: u64, finish: Finish) -> Done {
    Done {
        generated,
        prompt_tokens,
        prompt_ms: 1.0,
        decode_ms: 2.0,
        finish,
        drafts_accepted: None,
        drafts_offered: None,
        reused: None,
        expert_hits: None,
        expert_lookups: None,
    }
}

/// An application state whose worker is ready and whose engine hands every command to the returned receiver.
pub(super) async fn ready_state(
    tokenizer: &Arc<QwenCodec>,
) -> (AppState, mpsc::Receiver<GenerationCommand>) {
    let (commands, received) = mpsc::channel::<GenerationCommand>(1);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(tokenizer.clone());
    state.engine.client = Some(ChannelEngine::shared(commands));
    (state, received)
}

/// The tokens `ids` followed by the `DONE` of a generation that stopped with `finish`.
pub(super) fn token_events(ids: Vec<u32>, prompt_tokens: usize, finish: Finish) -> Vec<Event> {
    let generated = ids.len() as u64;
    let mut events = ids.into_iter().map(Event::Token).collect::<Vec<_>>();
    events.push(Event::Done(done(generated, prompt_tokens as u64, finish)));
    events
}

/// Hands `events` to the command's result channel, buffered or streamed; a closed stream is a test failure.
pub(super) async fn deliver(result: GenerationResult, events: Vec<Event>) {
    match result {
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
}

/// Like [`deliver`], but an early validation failure may close the generation receiver.
pub(super) async fn deliver_until_closed(result: GenerationResult, events: Vec<Event>) {
    match result {
        GenerationResult::Finished => panic!("unexpected finished command"),
        GenerationResult::Buffered(sender) => {
            sender.send(Ok(events)).unwrap();
        }
        GenerationResult::Streaming(sender) => {
            for event in events {
                if sender.send(Ok(event)).await.is_err() {
                    break;
                }
            }
        }
    }
}

/// A worker that takes one command, lets `check` look at the decoded prompt and answers with the tokens of `output`.
pub(super) fn spawn_worker(
    mut received: mpsc::Receiver<GenerationCommand>,
    tokenizer: Arc<QwenCodec>,
    output: String,
    finish: Finish,
    check: impl FnOnce(&str) + Send + 'static,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        check(&tokenizer.decode(&command.request.token_ids).unwrap());
        let ids = tokenizer.encode(&output, false).unwrap();
        let events = token_events(ids, command.request.token_ids.len(), finish);
        deliver(command.result, events).await;
    })
}

/// The status a live route answers with for a response that ends `expected` ("failed" is a bad gateway).
pub(super) fn status_for(expected: &str) -> StatusCode {
    if expected == "failed" {
        StatusCode::BAD_GATEWAY
    } else {
        StatusCode::OK
    }
}

/// The JSON body of `response`.
pub(super) async fn read_json(response: Response) -> Value {
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

/// Every remaining SSE event of `body`, parsed.
pub(super) async fn drain_sse(body: &mut Body) -> Vec<Value> {
    let mut events = Vec::new();
    while let Some(frame) = body.frame().await {
        events.push(parse_sse(&frame.unwrap().into_data().unwrap()));
    }
    events
}

/// Every SSE event of a streaming `response`, parsed.
pub(super) async fn read_sse(response: Response) -> Vec<Value> {
    drain_sse(&mut response.into_body()).await
}

/// The events carry the sequence numbers 0, 1, 2 ... in order.
pub(super) fn assert_sequence(events: &[Value]) {
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
    }
}

/// How many events end the response.
pub(super) fn terminal_count(events: &[Value]) -> usize {
    events
        .iter()
        .filter(|e| {
            matches!(
                e["type"].as_str(),
                Some("response.completed" | "response.incomplete" | "response.failed")
            )
        })
        .count()
}

/// The next frame of `body`, parsed, within `seconds`.
pub(super) async fn next_event(body: &mut Body, seconds: u64) -> Value {
    let frame = tokio::time::timeout(std::time::Duration::from_secs(seconds), body.frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    parse_sse(&frame.into_data().unwrap())
}

/// Sends `done` after the tokens already sent, closes the source and reads what the stream still publishes.
pub(super) async fn finish_stream(
    sender: mpsc::Sender<Result<Event, String>>,
    body: &mut Body,
    done: Done,
) -> Vec<Value> {
    sender.send(Ok(Event::Done(done))).await.unwrap();
    drop(sender);
    drain_sse(body).await
}

/// The `lookup(city)` function tool most tests declare.
pub(super) fn lookup_city_tool() -> Value {
    json!({"type": "function", "name": "lookup", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]
    }})
}

/// Sends the tokens `ids` to the stream's source.
pub(super) async fn feed_tokens(sender: &mpsc::Sender<Result<Event, String>>, ids: &[u32]) {
    for id in ids {
        sender.send(Ok(Event::Token(*id))).await.unwrap();
    }
}

/// Frames up to and including the first event of type `kind`, each read within two seconds.
pub(super) async fn read_until_type(body: &mut Body, kind: &str) -> Vec<Value> {
    let mut events = Vec::new();
    loop {
        let event = next_event(body, 2).await;
        let reached = event["type"] == kind;
        events.push(event);
        if reached {
            return events;
        }
    }
}
