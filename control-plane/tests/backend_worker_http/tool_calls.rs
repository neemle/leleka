//! Tool calls: the captured episode, custom tools and invalid calls.

use crate::harness::{
    Stack, assert_stream_invariants, body, scripted_text, sse_events, text_of, tool_markup,
};
use serde_json::{Value, json};

const LIVE_TOOL_EPISODE: &str =
    include_str!("../../../benchmarks/fixtures/responses/live-tool-episode.json");

/// The engine output the step expects: the tool markup of a call, or the answer text.
fn step_output(expect: &Value) -> String {
    if expect["type"] == "function_call" {
        tool_markup(
            expect["name"].as_str().unwrap(),
            &expect["arguments"].clone(),
        )
    } else {
        expect["text"].as_str().unwrap().to_owned()
    }
}

/// The step's request; after the first step the input replays the user turn, the previous call and its results.
fn step_request(step: &Value, stream: bool, previous: Option<&Value>) -> Value {
    let mut request = step["request"].clone();
    request["model"] = json!("fixture");
    request["stream"] = json!(stream);
    if let Some(call) = previous {
        let results: Vec<Value> = step["tool_results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|result| {
                json!({"type": "function_call_output", "call_id": call["call_id"], "output": result})
            })
            .collect();
        let mut input = vec![
            json!({"role": "user", "content": request["input"]}),
            call.clone(),
        ];
        input.extend(results);
        request["input"] = Value::Array(input);
    }
    request
}

fn completed_response(stream: bool, text: &str) -> Value {
    if stream {
        let events = sse_events(text);
        assert_stream_invariants(&events);
        assert_eq!(events.last().unwrap()["type"], "response.completed");
        events.last().unwrap()["response"].clone()
    } else {
        serde_json::from_str::<Value>(text).unwrap()
    }
}

/// Checks the response against the step's expectation; a function call is returned for the next step to replay.
fn assert_step_response(response: &Value, expect: &Value) -> Option<Value> {
    if expect["type"] != "function_call" {
        assert_eq!(text_of(response), expect["text"].as_str().unwrap());
        return None;
    }
    let call = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "function_call")
        .unwrap_or_else(|| panic!("no function_call in {response}"));
    assert_eq!(call["name"], expect["name"]);
    let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, expect["arguments"]);
    Some(json!({
        "type": "function_call", "call_id": call["call_id"],
        "name": call["name"], "arguments": call["arguments"]
    }))
}

/// The sanitized two-step tool episode (`live-tool-episode.json`) replayed through HTTP, JSON and SSE.
#[tokio::test]
async fn function_tool_episode_fixture_round_trips_in_json_and_sse() {
    let episode: Value = serde_json::from_str(LIVE_TOOL_EPISODE).unwrap();
    let steps = episode["steps"].as_array().unwrap();
    for stream in [false, true] {
        let stack = Stack::start(&format!("bw-tools-{stream}")).await;
        let mut previous: Option<Value> = None;
        for step in steps {
            let request = step_request(step, stream, previous.as_ref());
            let expect = &step["expect"][0];
            scripted_text(&stack.engine, &step_output(expect), 7);
            let (status, text) = stack.post("/v1/responses", &request).await;
            assert_eq!(status, 200, "{text}");
            let response = completed_response(stream, &text);
            previous = assert_step_response(&response, expect);
        }
        // The second prompt carries the call and its output as the template renders them.
        let second = &stack.engine.requests()[1].prompt;
        assert!(second.contains("CONFIRMED-731"), "{second}");
        assert!(second.contains("<function=lookup>"), "{second}");
        stack.finish().await;
    }
}

fn custom_tool_request(stream: bool) -> Value {
    let tool = json!({"type": "custom", "name": "run", "format": {"type": "text"}});
    body(json!({"stream": stream, "tools": [tool]}))
}

/// The streamed custom-tool response: the deltas spell the source; returns the final response.
fn streamed_custom_response(text: &str, source: &str) -> Value {
    let events = sse_events(text);
    assert_stream_invariants(&events);
    let joined: String = events
        .iter()
        .filter(|e| e["type"] == "response.custom_tool_call_input.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert_eq!(joined, source);
    events.last().unwrap()["response"].clone()
}

#[tokio::test]
async fn a_custom_tool_call_is_returned_as_custom_tool_call_input() {
    let stack = Stack::start("bw-custom").await;
    let source = "\n  print(\"Привіт\")\n";
    let markup = tool_markup("run", &json!({"input": source}));
    for stream in [false, true] {
        scripted_text(&stack.engine, &markup, 5);
        let (status, text) = stack
            .post("/v1/responses", &custom_tool_request(stream))
            .await;
        assert_eq!(status, 200, "{text}");
        let response = if stream {
            streamed_custom_response(&text, source)
        } else {
            serde_json::from_str(&text).unwrap()
        };
        let call = response["output"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        assert_eq!(call["type"], "custom_tool_call");
        assert_eq!(call["input"], source);
    }
    stack.finish().await;
}

#[tokio::test]
async fn an_invalid_tool_call_never_becomes_a_successful_function_call() {
    let stack = Stack::start("bw-badtool").await;
    // The model calls a tool that was not declared.
    scripted_text(
        &stack.engine,
        &tool_markup("undeclared", &json!({"key": "v"})),
        9,
    );
    let lookup = json!({"type": "function", "name": "lookup", "parameters": {"type": "object"}});
    let (status, text) = stack
        .post(
            "/v1/responses",
            &body(json!({"stream": true, "tools": [lookup]})),
        )
        .await;
    assert_eq!(status, 200, "{text}");
    let events = sse_events(&text);
    assert_stream_invariants(&events);
    assert_eq!(events.last().unwrap()["type"], "response.failed");
    assert!(
        !events
            .iter()
            .any(|e| e["type"] == "response.function_call_arguments.done")
    );
    stack.finish().await;
}
