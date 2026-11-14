//! What the golden captures cannot show: when the first bytes arrive, and what the gateway does when the client leaves.

use std::time::Duration;

use axum::{Json, body::Body, extract::State};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use leleka_control_plane::{
    responses::create,
    wire::{Event, Finish},
    worker::{GenerationCommand, GenerationResult},
};
use tokio::{sync::mpsc, sync::oneshot, task::JoinHandle};

use crate::{
    ONE_AT_A_TIME,
    capture::{read_response, ready_state},
    script::{Case, done_event, script_ids, token_events, worker_events},
    vocab::Codecs,
};

/// A worker that sends `ids`, waits for `gate`, then sends the `DONE` of a stop.
fn gated_worker(
    mut received: mpsc::Receiver<GenerationCommand>,
    ids: Vec<u32>,
    gate: oneshot::Receiver<()>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        let GenerationResult::Streaming(sender) = command.result else {
            panic!("a stream was asked for");
        };
        for event in token_events(&ids) {
            sender.send(event).await.unwrap();
        }
        gate.await.unwrap();
        let done = Event::Done(done_event(ids.len() as u64, Finish::Stop));
        sender.send(Ok(done)).await.unwrap();
    })
}

/// Frames up to and including the first one that contains `needle`, each read within five seconds.
async fn read_until(body: &mut Body, needle: &str) -> String {
    let mut text = String::new();
    while !text.contains(needle) {
        let frame = tokio::time::timeout(Duration::from_secs(5), body.frame()).await;
        let frame = frame
            .expect("no frame within five seconds")
            .expect("the stream ended")
            .unwrap();
        text.push_str(&String::from_utf8_lossy(&frame.into_data().unwrap()));
    }
    text
}

fn named(name: &str) -> Case {
    crate::cases()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap()
}

/// The reasoning is shown while the generation runs, before the worker reports `DONE`.
async fn assert_reasoning_arrives_before_done(name: &str, needle: &str) {
    let codecs = Codecs::new();
    let case = named(name);
    let (state, received) = ready_state(&codecs, case.gptoss).await;
    let (open, gate) = oneshot::channel();
    let worker = gated_worker(received, script_ids(&case, &codecs), gate);
    let response = create(State(state), Ok(Json(crate::capture::payload(&case, true)))).await;
    let mut body = response.into_body();
    let shown = read_until(&mut body, needle).await;
    assert!(
        !shown.contains("response.completed"),
        "{name}: the response completed before DONE was sent"
    );
    open.send(()).unwrap();
    let rest = read_until(&mut body, "response.completed").await;
    assert!(rest.contains("response.completed"), "{name}");
    worker.await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn reasoning_text_is_streamed_before_the_worker_is_done() {
    let _one = ONE_AT_A_TIME.lock().await;
    assert_reasoning_arrives_before_done("q-think-answer", "response.reasoning_text.delta").await;
    assert_reasoning_arrives_before_done("g-analysis-final", "response.reasoning_text.delta").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn plain_text_and_whole_calls_are_streamed_before_the_worker_is_done() {
    let _one = ONE_AT_A_TIME.lock().await;
    assert_reasoning_arrives_before_done("q-text", "response.output_text.delta").await;
    assert_reasoning_arrives_before_done("q-tools-call", "response.function_call_arguments.done")
        .await;
}

/// A client that leaves closes the source of the worker's events, in every mode of the stream.
async fn assert_source_closed_after_disconnect(name: &str) {
    let codecs = Codecs::new();
    let case = named(name);
    let (state, mut received) = ready_state(&codecs, case.gptoss).await;
    let watcher = tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        let GenerationResult::Streaming(sender) = command.result else {
            panic!("a stream was asked for");
        };
        tokio::time::timeout(Duration::from_secs(3), sender.closed())
            .await
            .is_ok()
    });
    let response = create(State(state), Ok(Json(crate::capture::payload(&case, true)))).await;
    let mut body = response.into_body();
    let _ = read_until(&mut body, "response.created").await;
    drop(body);
    assert!(
        watcher.await.unwrap(),
        "{name}: the source stayed open after the client left"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_closes_the_source_in_every_stream_mode() {
    let _one = ONE_AT_A_TIME.lock().await;
    for name in [
        "q-text",
        "q-tools-call",
        "q-structured-valid",
        "q-think-answer",
        "g-analysis-final",
    ] {
        assert_source_closed_after_disconnect(name).await;
    }
}

/// The 400 a gpt-oss request gets when its body also carries `extra`.
async fn refusal_for(extra: serde_json::Value, codecs: &Codecs) -> String {
    let case = named("g-final-only");
    let (state, _received) = ready_state(codecs, true).await;
    let mut body = crate::capture::payload(&case, false);
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    crate::capture::capture(create(State(state), Ok(Json(body))).await).await
}

/// The first sampler of the request that the gpt-oss worker lacks is named in a 400 before any engine work.
#[tokio::test(flavor = "multi_thread")]
async fn a_sampler_the_gptoss_worker_lacks_is_refused_and_named() {
    let _one = ONE_AT_A_TIME.lock().await;
    let codecs = Codecs::new();
    let refused = [
        (json!({"top_k": 5}), "top_k"),
        (json!({"min_p": 0.1}), "min_p"),
        (json!({"repetition_penalty": 1.2}), "repetition_penalty"),
        (json!({"frequency_penalty": 0.5}), "frequency_penalty"),
        (json!({"presence_penalty": 0.5}), "presence_penalty"),
        (json!({"min_p": 0.1, "top_k": 5}), "top_k"),
    ];
    for (extra, param) in refused {
        let text = refusal_for(extra, &codecs).await;
        assert!(text.starts_with("400 "), "{param}: {text}");
        assert!(
            text.contains(&format!("\"param\":\"{param}\"")),
            "{param}: {text}"
        );
        assert!(
            text.contains("supports temperature, top_p and seed only"),
            "{param}: {text}"
        );
    }
}

/// The `response` of the `response.completed` event of a stream, as the client read it (not normalised).
fn completed_response(stream: &str) -> Value {
    let data = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "));
    let events = data.map(|data| serde_json::from_str::<Value>(data).unwrap());
    let mut events = events;
    events
        .find(|event| event["type"] == "response.completed")
        .unwrap()["response"]
        .clone()
}

/// A stored response is the one the client was sent, streamed or not.
async fn assert_stored_copy_equals_the_sent_one(name: &str, stream: bool) {
    let codecs = Codecs::new();
    let case = named(name);
    let (state, received) = ready_state(&codecs, case.gptoss).await;
    let worker = crate::capture::answer_once(received, worker_events(&case, &codecs));
    let mut body = crate::capture::payload(&case, stream);
    body["store"] = json!(true);
    let sent = read_response(create(State(state.clone()), Ok(Json(body))).await).await;
    worker.await.unwrap();
    let sent = if stream {
        completed_response(&sent)
    } else {
        serde_json::from_str(sent.split_once('\n').unwrap().1).unwrap()
    };
    let id = sent["id"].as_str().unwrap().to_owned();
    let stored = state.services.responses.response(&id).await;
    assert_eq!(stored, Some(sent), "{name} stream={stream}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_stored_response_is_the_one_the_client_was_sent() {
    let _one = ONE_AT_A_TIME.lock().await;
    for name in [
        "q-text",
        "q-tools-call",
        "q-think-answer",
        "q-structured-valid",
        "g-call",
        "g-analysis-final",
    ] {
        for stream in [true, false] {
            assert_stored_copy_equals_the_sent_one(name, stream).await;
        }
    }
}

/// A client that leaves after the worker's `DONE` (while the response is read, or its last reasoning flushed) does not
/// leave the stream running: the source is closed once the stream is over.
async fn assert_source_closed_after_disconnect_at_done(name: &str) {
    let codecs = Codecs::new();
    let case = named(name);
    let (state, mut received) = ready_state(&codecs, case.gptoss).await;
    let events = worker_events(&case, &codecs);
    let watcher = tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        let GenerationResult::Streaming(sender) = command.result else {
            panic!("a stream was asked for");
        };
        for event in events {
            let _ = sender.send(event).await;
        }
        tokio::time::timeout(Duration::from_secs(3), sender.closed())
            .await
            .is_ok()
    });
    let response = create(State(state), Ok(Json(crate::capture::payload(&case, true)))).await;
    let mut body = response.into_body();
    let _ = read_until(&mut body, "response.created").await;
    drop(body);
    assert!(
        watcher.await.unwrap(),
        "{name}: the source stayed open after the client left"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_at_done_closes_the_source() {
    let _one = ONE_AT_A_TIME.lock().await;
    let names = [
        "q-think-unclosed-length",
        "q-think-answer",
        "q-structured-valid",
        "q-tools-call",
        "g-analysis-cut-length",
    ];
    for name in names {
        assert_source_closed_after_disconnect_at_done(name).await;
    }
}
