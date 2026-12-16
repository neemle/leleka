//! While a generation says nothing (prefill, buffered output, a tool call being written), every streaming surface keeps
//! sending a protocol event: a client counts events as activity, an SSE comment it does not. The clock is paused once
//! the stream has started, so the silence costs no real time.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{Json, body::Body, extract::State, response::Response};
use http_body_util::BodyExt;
use leleka_control_plane::{
    app::AppState,
    chat, messages,
    ports::{BoxFuture, EngineClient},
    queue::Error as QueueError,
    responses,
    wire::{Done, Event, Finish},
    worker::{GenerationCommand, GenerationResult, WorkerState},
};
use serde_json::{Value, json};
use tokio::{sync::mpsc, time::timeout};

mod common;

type Tokens = mpsc::Sender<Result<Event, String>>;

/// An engine that takes the command and stays silent until the test speaks through the kept sender.
#[derive(Default)]
struct SilentEngine(Mutex<Option<Tokens>>);

impl EngineClient for SilentEngine {
    fn submit(
        &self,
        mut command: GenerationCommand,
        _budget: Option<Duration>,
    ) -> BoxFuture<'_, Result<(), QueueError>> {
        if let GenerationResult::Streaming(sender) = std::mem::replace(&mut command.result, GenerationResult::Finished)
        {
            *self.0.lock().unwrap() = Some(sender);
        }
        Box::pin(async { Ok(()) })
    }

    fn queue_capacity(&self) -> usize {
        1
    }

    fn queue_used(&self) -> usize {
        0
    }
}

async fn silent_state(name: &str) -> (AppState, Arc<SilentEngine>) {
    let dir = common::scratch(name);
    let tokenizer = common::tokenizer(&dir);
    let engine = Arc::new(SilentEngine::default());
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(Arc::new(leleka_control_plane::codec::qwen_codec_shared(tokenizer)));
    state.engine.client = Some(engine.clone());
    (state, engine)
}

/// The next chunk of the body, or `None` when the body ended.
async fn chunk(body: &mut Body) -> Option<String> {
    let frame = body.frame().await?.unwrap();
    Some(String::from_utf8(frame.into_data().unwrap().to_vec()).unwrap())
}

/// The JSON of an SSE event; `None` for a comment and for the `[DONE]` marker.
fn event(chunk: &str) -> Option<Value> {
    let data = chunk.lines().find_map(|line| line.strip_prefix("data: "))?;
    serde_json::from_str(data).ok()
}

/// A stream that has said everything it says before the first token.
struct Silent {
    body: Body,
    said: Vec<Value>,
}

impl Silent {
    async fn after_prelude(response: Response) -> Self {
        assert_eq!(response.status(), 200);
        tokio::time::pause();
        let mut silent = Self { body: response.into_body(), said: Vec::new() };
        while let Ok(next) = timeout(Duration::from_secs(1), chunk(&mut silent.body)).await {
            silent.said.extend(event(&next.expect("stream ended before the generation did")));
        }
        silent
    }

    /// The next event, past any comment: all that a client counting events sees.
    async fn next_event(&mut self) -> Value {
        loop {
            let next = chunk(&mut self.body).await.expect("stream ended while the generation was silent");
            if let Some(event) = event(&next) {
                return event;
            }
        }
    }

    /// Four intervals of silence: each must bring an event, not only a comment.
    async fn heartbeats(&mut self) -> Vec<Value> {
        let mut beats = Vec::new();
        for _ in 0..4 {
            let beat = timeout(Duration::from_secs(16), self.next_event()).await;
            beats.push(beat.expect("no event for 16 s of silence"));
        }
        self.said.extend(beats.clone());
        beats
    }

    /// The events up to the end of the stream; the stream must end by itself.
    async fn rest(mut self) -> (Vec<Value>, String) {
        let mut raw = String::new();
        while let Some(next) = timeout(Duration::from_secs(60), chunk(&mut self.body)).await.expect("stream hangs") {
            self.said.extend(event(&next));
            raw.push_str(&next);
        }
        (self.said, raw)
    }
}

/// The engine answers with the byte token `O` and stops.
async fn answer(engine: &SilentEngine) {
    let tokens = engine.0.lock().unwrap().take().expect("the engine was asked to stream");
    tokens.send(Ok(Event::Token(u32::from(b'O')))).await.unwrap();
    let done = Done {
        generated: 1,
        prompt_tokens: 1,
        prompt_ms: 0.0,
        decode_ms: 0.0,
        finish: Finish::Stop,
        drafts_accepted: None,
        drafts_offered: None,
        reused: None,
        expert_hits: None,
        expert_lookups: None,
    };
    tokens.send(Ok(Event::Done(done))).await.unwrap();
}

async fn fail(engine: &SilentEngine) {
    let tokens = engine.0.lock().unwrap().take().expect("the engine was asked to stream");
    tokens.send(Err("mock worker failure".to_owned())).await.unwrap();
}

async fn responses_stream(name: &str, extra: Value) -> (Silent, Arc<SilentEngine>) {
    let (state, engine) = silent_state(name).await;
    let mut request = json!({"model":"leleka-local","input":"Hello","reasoning":{"effort":"none"},"stream":true});
    request.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let response = responses::create(State(state), Ok(Json(request))).await;
    (Silent::after_prelude(response).await, engine)
}

fn assert_numbered(events: &[Value]) {
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index, "{event}");
    }
}

#[tokio::test]
async fn silent_responses_stream_repeats_in_progress_and_stays_numbered() {
    let function = json!({"type":"function","name":"lookup","parameters":{"type":"object","properties":{}}});
    let cases = [
        ("hb-text", json!({})),
        ("hb-tools", json!({"tools":[function]})),
        ("hb-json", json!({"text":{"format":{"type":"json_object"}}})),
    ];
    for (name, extra) in cases {
        let (mut silent, engine) = responses_stream(name, extra).await;
        for beat in silent.heartbeats().await {
            assert_eq!(beat["type"], "response.in_progress", "{name}: {beat}");
            assert_eq!(beat["response"]["status"], "in_progress", "{name}: {beat}");
            assert_eq!(beat["response"]["output"], json!([]), "{name}: {beat}");
        }
        fail(&engine).await;
        let (events, _) = silent.rest().await;
        assert_numbered(&events);
        assert_eq!(events.last().unwrap()["type"], "response.failed", "{name}");
        tokio::time::resume();
    }
}

#[tokio::test]
async fn completed_responses_stream_stays_numbered_after_heartbeats() {
    let (mut silent, engine) = responses_stream("hb-done", json!({})).await;
    silent.heartbeats().await;
    answer(&engine).await;
    let (events, _) = silent.rest().await;
    assert_numbered(&events);
    let last = events.last().unwrap();
    assert_eq!(last["type"], "response.completed");
    assert_eq!(last["response"]["output"][0]["content"][0]["text"], "O");
}

#[tokio::test]
async fn silent_chat_stream_sends_empty_deltas() {
    let (state, engine) = silent_state("hb-chat").await;
    let request = json!({"model":"leleka-local","messages":[{"role":"user","content":"Hello"}],
        "reasoning_effort":"none","stream":true});
    let mut silent = Silent::after_prelude(chat::create(State(state), Ok(Json(request))).await).await;
    assert_eq!(silent.said.len(), 1, "only the role chunk opens the stream: {:?}", silent.said);
    let id = silent.said[0]["id"].clone();
    for beat in silent.heartbeats().await {
        assert_eq!(beat["object"], "chat.completion.chunk", "{beat}");
        assert_eq!(beat["id"], id, "{beat}");
        assert_eq!(beat["choices"][0]["delta"], json!({}), "{beat}");
        assert_eq!(beat["choices"][0]["finish_reason"], Value::Null, "{beat}");
    }
    answer(&engine).await;
    let (events, raw) = silent.rest().await;
    let text: String = events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "O");
    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "stop");
    assert!(raw.ends_with("data: [DONE]\n\n"), "{raw}");
}

#[tokio::test]
async fn silent_messages_stream_sends_pings() {
    let (state, engine) = silent_state("hb-messages").await;
    let request =
        json!({"model":"leleka-local","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true});
    let mut silent = Silent::after_prelude(messages::create(State(state), Ok(Json(request))).await).await;
    assert_eq!(silent.said.len(), 1, "only message_start opens the stream: {:?}", silent.said);
    for beat in silent.heartbeats().await {
        assert_eq!(beat, json!({"type":"ping"}));
    }
    answer(&engine).await;
    let (events, _) = silent.rest().await;
    assert_eq!(events.last().unwrap(), &json!({"type":"message_stop"}));
}
