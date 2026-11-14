//! Running a case through the real `create` handler and reading what a client would read.

use std::sync::Arc;

use axum::{Json, extract::State, response::Response};
use http_body_util::BodyExt;
use leleka_sampler_ref::RequestSampling;
use serde_json::{Value, json};
use leleka_control_plane::{
    adapters::ChannelEngine,
    app::AppState,
    codec::TextCodec,
    responses::{create, set_tool_call_recovery},
    wire::Event,
    worker::{GenerationCommand, GenerationResult, WorkerState},
};
use tokio::{sync::mpsc, task::JoinHandle};

use crate::{
    script::{Case, worker_events},
    vocab::Codecs,
};

/// An application state whose worker is ready and whose engine hands every command to the returned receiver.
pub async fn ready_state(
    codecs: &Codecs,
    gptoss: bool,
) -> (AppState, mpsc::Receiver<GenerationCommand>) {
    let (commands, received) = mpsc::channel::<GenerationCommand>(1);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    let codec: Arc<dyn TextCodec> = if gptoss {
        codecs.gptoss.clone()
    } else {
        codecs.qwen.clone()
    };
    state.model.tokenizer = Some(codec);
    state.engine.client = Some(ChannelEngine::shared(commands));
    (state, received)
}

/// A worker that takes one command and answers it with `events`, buffered or streamed; it reports the sampling it was
/// asked for.
pub fn answer_once(
    mut received: mpsc::Receiver<GenerationCommand>,
    events: Vec<Result<Event, String>>,
) -> JoinHandle<RequestSampling> {
    tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        let sampling = command.request.sampling.clone();
        match command.result {
            GenerationResult::Finished => panic!("unexpected finished command"),
            GenerationResult::Buffered(sender) => {
                let _ = sender.send(events.into_iter().collect::<Result<Vec<_>, _>>());
            }
            GenerationResult::Streaming(sender) => {
                for event in events {
                    if sender.send(event).await.is_err() {
                        break;
                    }
                }
            }
        }
        sampling
    })
}

/// The ids replaced by `<kind>_ID<k>`, `k` counting the distinct ids by first appearance, the numeric suffix kept
/// (`call_ID3_1`); the timestamps replaced by 0.
pub fn normalize(text: &str) -> String {
    let ids =
        regex::Regex::new(r"\b(resp|msg|rs|fc|ctc|call)_[0-9a-f]+_[0-9a-f]+(_[0-9]+)?").unwrap();
    let times = regex::Regex::new(r#""(created_at|completed_at)":[0-9]+"#).unwrap();
    let mut seen: Vec<String> = Vec::new();
    let text = ids.replace_all(text, |found: &regex::Captures| {
        let id = found[0].to_owned();
        let k = seen
            .iter()
            .position(|known| *known == id)
            .unwrap_or_else(|| {
                seen.push(id);
                seen.len() - 1
            });
        format!(
            "{}_ID{}{}",
            &found[1],
            k,
            found.get(2).map_or("", |suffix| suffix.as_str())
        )
    });
    times.replace_all(&text, r#""${1}":0"#).into_owned()
}

/// Status, content type and body of a response, as sent; a stream is read frame by frame.
pub async fn read_response(response: Response) -> String {
    let status = response.status().as_u16();
    let kind = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok());
    let mut text = format!("{status} {}\n", kind.unwrap_or(""));
    let mut body = response.into_body();
    while let Some(frame) = body.frame().await {
        text.push_str(&String::from_utf8_lossy(
            &frame.unwrap().into_data().unwrap(),
        ));
    }
    text
}

/// What a client reads, with the volatile parts replaced.
pub async fn capture(response: Response) -> String {
    normalize(&read_response(response).await)
}

/// The request body of a case in one mode.
pub fn payload(case: &Case, stream: bool) -> Value {
    let mut payload =
        json!({"model": "strata-local", "input": "test", "stream": stream, "store": false});
    payload
        .as_object_mut()
        .unwrap()
        .extend(case.request.as_object().unwrap().clone());
    payload
}

/// The capture of one case in one mode.
pub async fn run_case(case: &Case, stream: bool, codecs: &Codecs) -> String {
    let (state, received) = ready_state(codecs, case.gptoss).await;
    let worker = answer_once(received, worker_events(case, codecs));
    set_tool_call_recovery(case.recovery);
    let response = create(State(state), Ok(Json(payload(case, stream)))).await;
    let text = capture(response).await;
    set_tool_call_recovery(false);
    worker.await.unwrap();
    text
}
