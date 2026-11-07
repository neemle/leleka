//! Stateless and stored replay of function results into the next prompt.

use super::super::*;
use super::fixtures::{make_request, test_identity, test_tokenizer, usage};
use super::live::{deliver, read_json, ready_state, token_events};
use crate::codec::QwenCodec;
use axum::extract::State;
use std::fs;
use std::sync::Arc;
use tokio::task::JoinHandle;

fn weather_trace() -> ResponseTrace {
    let request = make_request(json!({"tools": [{"type": "function", "name": "lookup"}]}));
    let items = [
        OutputItem::Text {
            deltas: vec!["Hello".into(), " there".into()],
        },
        OutputItem::FunctionCall {
            name: "lookup".into(),
            call_id: "call_1".into(),
            argument_deltas: vec!["{\"x\":".into(), "1}".into()],
        },
    ];
    ResponseTrace::build(&request, &items, usage(), test_identity("resp_test")).unwrap()
}

#[test]
fn replay_preserves_text_and_tool_arguments_and_terminates() {
    let trace = weather_trace();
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
    let (state, mut received) = ready_state(&tokenizer).await;
    let worker = tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        let prompt = tokenizer.decode(&command.request.token_ids).unwrap();
        assert!(prompt.contains("<function=lookup>"));
        assert!(prompt.contains("<tool_response>\n3°C\n</tool_response>"));
        let events = token_events(vec![79, 75], command.request.token_ids.len(), Finish::Stop);
        deliver(command.result, events).await;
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
    let body = read_json(response).await;
    assert_eq!(body["output"][0]["content"][0]["text"], "OK");
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

const CUSTOM_CALL: &str = concat!(
    "<tool_call>\n<function=lookup>\n<parameter=input>\nOslo\n</parameter>\n</function>\n",
    "</tool_call>"
);
const FUNCTION_CALL: &str = concat!(
    "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n",
    "</tool_call>"
);

/// The generation of turn `turn` of the stored-replay conversation: a call first, then the answer.
fn replay_output(turn: usize, custom: bool) -> &'static str {
    match (turn, custom) {
        (0, true) => CUSTOM_CALL,
        (0, false) => FUNCTION_CALL,
        _ => "3°C",
    }
}

/// A worker for the two turns of a stored-response conversation; the second prompt must carry the first turn.
fn spawn_two_turn_worker(
    mut received: tokio::sync::mpsc::Receiver<GenerationCommand>,
    tokenizer: Arc<QwenCodec>,
    custom: bool,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        for turn in 0..2 {
            let command = received.recv().await.unwrap();
            let prompt = tokenizer.decode(&command.request.token_ids).unwrap();
            if turn == 1 {
                assert!(prompt.contains("Weather in Oslo?"));
                assert!(prompt.contains("<function=lookup>"));
                assert!(prompt.contains("<tool_response>\n3°C\n</tool_response>"));
            }
            let ids = tokenizer
                .encode(replay_output(turn, custom), false)
                .unwrap();
            let events = token_events(ids, command.request.token_ids.len(), Finish::Stop);
            deliver(command.result, events).await;
        }
    })
}

fn first_turn_payload(custom: bool) -> Value {
    let tool = if custom {
        json!({"type":"custom","name":"lookup"})
    } else {
        let parameters = json!({"type":"object","properties":{"city":{"type":"string"}}});
        json!({"type":"function","name":"lookup","parameters":parameters})
    };
    json!({
        "model":"strata-local", "reasoning":{"effort":"none"},
        "input":"Weather in Oslo?", "tools":[tool]
    })
}

fn second_turn_payload(id: &str, call_id: &str, custom: bool) -> Value {
    let kind = if custom {
        "custom_tool_call_output"
    } else {
        "function_call_output"
    };
    json!({
        "model":"strata-local", "reasoning":{"effort":"none"},
        "previous_response_id":id, "store":true,
        "input":[{"type":kind,"call_id":call_id,"output":"3°C"}]
    })
}

fn assert_first_turn_is_a_call(first: &Value, custom: bool) {
    assert_eq!(first["store"], true);
    let kind = if custom {
        "custom_tool_call"
    } else {
        "function_call"
    };
    assert_eq!(first["output"][0]["type"], kind);
    if custom {
        assert_eq!(first["output"][0]["input"], "Oslo");
    }
}

async fn run_stored_replay(custom: bool) {
    let (tokenizer, root) = test_tokenizer();
    let (state, received) = ready_state(&tokenizer).await;
    let worker = spawn_two_turn_worker(received, tokenizer, custom);
    let response = create(State(state.clone()), Ok(Json(first_turn_payload(custom)))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let first = read_json(response).await;
    assert_first_turn_is_a_call(&first, custom);
    let id = first["id"].as_str().unwrap();
    let call_id = first["output"][0]["call_id"].as_str().unwrap();
    let response = create(
        State(state.clone()),
        Ok(Json(second_turn_payload(id, call_id, custom))),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let second = read_json(response).await;
    assert_eq!(second["previous_response_id"], id);
    assert_eq!(second["output"][0]["content"][0]["text"], "3°C");
    let unknown = json!({
        "model":"strata-local", "reasoning":{"effort":"none"},
        "previous_response_id":"resp_missing", "input":"next"
    });
    let missing = create(State(state), Ok(Json(unknown))).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn stored_response_id_replays_function_and_custom_calls_into_next_prompt() {
    for custom in [false, true] {
        run_stored_replay(custom).await;
    }
}
