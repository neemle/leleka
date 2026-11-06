//! Live endpoint: typed tool arguments in JSON and SSE and the order of a streamed answer.

use super::super::*;
use super::fixtures::{parse_sse, test_tokenizer};
use super::live::{
    assert_sequence, deliver_until_closed, done, drain_sse, next_event, read_json, read_sse,
    ready_state, spawn_worker, token_events,
};
use crate::wire::Done;
use axum::body::Body;
use axum::extract::State;
use http_body_util::BodyExt;
use std::fs;

const WEATHER_CALL: &str = concat!(
    "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n2\n",
    "</parameter>\n</function>\n</tool_call>"
);

const NULLABLE_CALL: &str = concat!(
    "<tool_call><function=lookup><parameter=id>123</parameter><parameter=empty>null</parameter>",
    "<parameter=quoted>\"123\"</parameter><parameter=days>2</parameter></function></tool_call>"
);

// JSON objects keep the order the model wrote them in (serde_json preserve_order, which the Harmony renderer needs for
// schema property order).
const NULLABLE_ARGS: &str = r#"{"id":"123","empty":null,"quoted":"\"123\"","days":2}"#;

fn weather_payload() -> Value {
    let parameters = json!({
        "type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}
    });
    json!({
        "model": "strata-local", "input": "Weather?", "reasoning": {"effort": "none"},
        "tools": [{"type":"function","name":"lookup","description":"Check weather","parameters":parameters}]
    })
}

#[tokio::test]
async fn nonstreaming_tool_call_keeps_typed_arguments() {
    let (tokenizer, root) = test_tokenizer();
    let (state, received) = ready_state(&tokenizer).await;
    let worker = spawn_worker(
        received,
        tokenizer,
        WEATHER_CALL.to_owned(),
        Finish::Stop,
        |prompt| {
            assert!(prompt.contains("# Tools"));
            assert!(prompt.contains("lookup"));
        },
    );
    let response = create(State(state), Ok(Json(weather_payload()))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let response = read_json(response).await;
    assert_eq!(response["output"][0]["type"], "function_call");
    assert_eq!(response["output"][0]["name"], "lookup");
    let args: Value =
        serde_json::from_str(response["output"][0]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city":"Oslo","days":2}));
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

fn nullable_payload(stream: bool, thinking: bool, valid: bool) -> Value {
    let parameters = json!({
        "type":"object","properties":{
            "id":{"type":["string","null"],"enum":[if valid { "123" } else { "456" },null]},
            "empty":{"type":["string","null"]},
            "quoted":{"type":["string","null"]},
            "days":{"type":"integer"}
        },"required":["id","empty","quoted","days"],"additionalProperties":false
    });
    json!({
        "model":"strata-local", "input":"Lookup", "stream":stream,
        "reasoning":{"effort":if thinking { "low" } else { "none" }},
        "tools":[{"type":"function","name":"lookup","parameters":parameters}],"store":false
    })
}

/// Streaming is transport only; neither mode rewrites the schema/prompt.
fn nullable_prompt(payload: &Value) -> String {
    let mut payload = payload.clone();
    payload["stream"] = json!(false);
    render_request_prompt(&serde_json::from_value(payload).unwrap()).unwrap()
}

fn check_nullable_events(events: &[Value], valid: bool) {
    assert_sequence(events);
    let terminal = if valid {
        "response.completed"
    } else {
        "response.failed"
    };
    assert_eq!(events.last().unwrap()["type"], terminal);
    assert_eq!(events.iter().filter(|e| e["type"] == terminal).count(), 1);
    let calls = events
        .iter()
        .filter(|e| e["type"] == "response.function_call_arguments.done")
        .collect::<Vec<_>>();
    if valid {
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["arguments"], NULLABLE_ARGS);
    } else {
        assert!(calls.is_empty());
        assert!(!events.iter().any(|e| {
            e["type"] == "response.function_call_arguments.delta"
                || (e["type"] == "response.output_item.added"
                    && e["item"]["type"] == "function_call")
        }));
    }
}

async fn read_nullable_response(response: Response, stream: bool, valid: bool) -> Value {
    if stream {
        assert_eq!(response.status(), StatusCode::OK);
        let events = read_sse(response).await;
        check_nullable_events(&events, valid);
        return events.last().unwrap()["response"].clone();
    }
    assert_eq!(
        response.status(),
        if valid {
            StatusCode::OK
        } else {
            StatusCode::BAD_GATEWAY
        }
    );
    read_json(response).await
}

/// A worker that checks that it was handed the prompt of the non-streaming request and answers with `output`.
fn spawn_nullable_worker(
    mut received: tokio::sync::mpsc::Receiver<GenerationCommand>,
    tokenizer: std::sync::Arc<crate::codec::QwenCodec>,
    output: String,
    expected_prompt: String,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let command = received.recv().await.unwrap();
        assert_eq!(
            tokenizer.decode(&command.request.token_ids).unwrap(),
            expected_prompt
        );
        let ids = tokenizer.encode(&output, false).unwrap();
        let events = token_events(ids, command.request.token_ids.len(), Finish::Stop);
        deliver_until_closed(command.result, events).await;
    })
}

fn assert_one_call_with_nullable_arguments(final_response: &Value) {
    let output = final_response["output"].as_array().unwrap();
    let calls = output
        .iter()
        .filter(|i| i["type"] == "function_call")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["arguments"], NULLABLE_ARGS);
}

async fn run_nullable_case(stream: bool, thinking: bool, valid: bool) {
    let (tokenizer, root) = test_tokenizer();
    let (state, received) = ready_state(&tokenizer).await;
    let output = format!(
        "{}{NULLABLE_CALL}",
        if thinking { "Think.</think>\n\n" } else { "" }
    );
    let payload = nullable_payload(stream, thinking, valid);
    let expected_prompt = nullable_prompt(&payload);
    let worker = spawn_nullable_worker(received, tokenizer, output, expected_prompt);
    let response = create(State(state), Ok(Json(payload))).await;
    let final_response = read_nullable_response(response, stream, valid).await;
    if valid {
        assert_one_call_with_nullable_arguments(&final_response);
    }
    worker.await.unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn nullable_tool_arguments_agree_across_json_and_live_sse() {
    for stream in [false, true] {
        for thinking in [false, true] {
            for valid in [false, true] {
                run_nullable_case(stream, thinking, valid).await;
            }
        }
    }
}

async fn read_frames(body: &mut Body, count: usize) -> Vec<Value> {
    let mut frames = Vec::new();
    for _ in 0..count {
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        frames.push(parse_sse(&frame));
    }
    frames
}

async fn assert_streamed_in_order(state: &AppState, observed: &[Value]) {
    assert_sequence(observed);
    assert_eq!(observed.first().unwrap()["type"], "response.created");
    let final_event = observed.last().unwrap();
    assert_eq!(final_event["type"], "response.completed");
    assert_eq!(
        final_event["response"]["output"][0]["content"][0]["text"],
        "OK"
    );
    let id = final_event["response"]["id"].as_str().unwrap();
    assert!(
        state
            .services
            .responses
            .transcript(id, "strata-local")
            .await
            .is_some()
    );
}

#[tokio::test]
async fn streaming_endpoint_sends_text_before_done_and_finishes_in_order() {
    let (tokenizer, root) = test_tokenizer();
    let (state, mut received) = ready_state(&tokenizer).await;
    let payload = json!({"model": "strata-local", "input": "Hello", "stream": true, "reasoning": {"effort": "none"}});
    let response = create(State(state.clone()), Ok(Json(payload))).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let command = received.recv().await.unwrap();
    let prompt_tokens = command.request.token_ids.len() as u64;
    let GenerationResult::Streaming(engine_events) = command.result else {
        panic!("expected streaming generation");
    };
    let mut body = response.into_body();
    let mut observed = read_frames(&mut body, 4).await;
    engine_events.send(Ok(Event::Token(79))).await.unwrap();
    let early = next_event(&mut body, 1).await;
    assert_eq!(early["type"], "response.output_text.delta");
    assert_eq!(early["delta"], "O");
    observed.push(early);
    engine_events.send(Ok(Event::Token(75))).await.unwrap();
    let finished = Done {
        reused: Some(0),
        ..done(2, prompt_tokens, Finish::Stop)
    };
    engine_events.send(Ok(Event::Done(finished))).await.unwrap();
    drop(engine_events);
    observed.extend(drain_sse(&mut body).await);
    assert_streamed_in_order(&state, &observed).await;
    fs::remove_dir_all(root).unwrap();
}
