//! The tool publisher: sequence, atomicity, sanitized failure and replay.

use crate::harness::{function, request};
use serde_json::{Value, json};
use strata_desktop_core::runtime_rpc::proto::Usage;
use strata_desktop_core::runtime_tool_response::ToolResponse;
use strata_desktop_core::runtime_tools::{ValidatedSegment, prepare};

fn usage() -> Usage {
    Usage {
        input_tokens: 17,
        output_tokens: 9,
        reused_input_tokens: 3,
    }
}

fn events(bytes: &[axum::body::Bytes]) -> Vec<Value> {
    bytes
        .iter()
        .map(|bytes| {
            let text = std::str::from_utf8(bytes).unwrap();
            let data = text
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap();
            let value: Value = serde_json::from_str(data).unwrap();
            assert!(text.starts_with(&format!("event: {}\n", value["type"].as_str().unwrap())));
            value
        })
        .collect()
}

fn function_item() -> ValidatedSegment {
    ValidatedSegment::Call(
        json!({"type":"function_call","name":"read","arguments":"{\"path\":\"fixture\"}"}),
    )
}

fn mixed_segments(long_text: &str) -> Vec<ValidatedSegment> {
    vec![
        ValidatedSegment::Text(String::new()),
        ValidatedSegment::Text(long_text.to_string()),
        function_item(),
        ValidatedSegment::Call(
            json!({"type":"custom_tool_call","name":"run","namespace":"ops","input":"MOVE 12"}),
        ),
    ]
}

fn assert_output_items_follow_their_added_events(all: &[Value], response: &Value) {
    let output = response["output"].as_array().unwrap();
    assert_eq!(output.len(), 3);
    assert_eq!(
        response["usage"],
        json!({"input_tokens":17,"output_tokens":9,"total_tokens":26,"input_tokens_details":{"cached_tokens":3}})
    );
    let added: Vec<_> = all
        .iter()
        .filter(|e| e["type"] == "response.output_item.added")
        .collect();
    assert_eq!(
        added
            .iter()
            .map(|e| e["output_index"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    for index in 1..3 {
        assert_added_matches_output(added[index], &output[index]);
    }
    assert_ne!(output[1]["call_id"], output[2]["call_id"]);
}

fn assert_added_matches_output(added: &Value, output: &Value) {
    assert_eq!(added["item"]["id"], output["id"]);
    assert_eq!(added["item"]["call_id"], output["call_id"]);
    assert_eq!(output["status"], "completed");
    assert!(output["call_id"].as_str().unwrap().starts_with("call_"));
}

fn assert_text_deltas_rebuild(all: &[Value], long_text: &str) {
    let reconstructed: String = all
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert_eq!(reconstructed, long_text);
}

/// Opens the response once: two events with an empty output, and a second `beginning` is silent.
fn open_response(publisher: &mut ToolResponse) -> Vec<axum::body::Bytes> {
    let opening = publisher.beginning();
    assert_eq!(opening.len(), 2);
    assert!(
        events(&opening)
            .iter()
            .all(|e| e["response"]["output"] == json!([]))
    );
    assert!(publisher.beginning().is_empty());
    opening
}

fn assert_one_completed_terminal(all: &[Value], response: &Value) {
    assert_eq!(
        all.iter()
            .filter(|e| e["type"] == "response.completed")
            .count(),
        1
    );
    assert_eq!(all.last().unwrap()["response"], *response);
}

#[test]
fn publisher_indices_sequence_ids_and_deltas_have_one_terminal() {
    let mut publisher = ToolResponse::new("resp_fixed".into(), "native_fixture".into());
    let opening = open_response(&mut publisher);
    let long_text = format!("{}🦩", "x".repeat(8191));
    let (completion, response) = publisher
        .complete(mixed_segments(&long_text), &usage(), "stop")
        .unwrap();
    let mut all = events(&opening);
    all.extend(events(&completion));
    for (index, event) in all.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
        assert_eq!(event["response_id"], "resp_fixed");
    }
    assert_output_items_follow_their_added_events(&all, &response);
    assert_text_deltas_rebuild(&all, &long_text);
    assert_one_completed_terminal(&all, &response);
    assert!(publisher.complete(vec![], &usage(), "stop").is_err());
    let (after, unchanged) = publisher.failed("invalid_tool_output");
    assert!(after.is_empty());
    assert_eq!(unchanged, response);
}

fn refuses_unusable_usage(publisher: &mut ToolResponse) {
    for bad in [
        Usage {
            input_tokens: u64::MAX,
            output_tokens: 1,
            reused_input_tokens: 0,
        },
        Usage {
            input_tokens: 1,
            output_tokens: 0,
            reused_input_tokens: 2,
        },
    ] {
        assert!(
            publisher
                .complete(vec![function_item()], &bad, "stop")
                .is_err()
        );
    }
}

fn refuses_oversized_segment_lists(publisher: &mut ToolResponse) {
    for segments in [
        vec![ValidatedSegment::Text("x".repeat(8 * 1024 * 1024 + 1))],
        (0..129).map(|_| function_item()).collect(),
        (0..1025)
            .map(|_| ValidatedSegment::Text(String::new()))
            .collect(),
    ] {
        assert!(publisher.complete(segments, &usage(), "stop").is_err());
    }
}

fn refuses_late_invalid_item(publisher: &mut ToolResponse) {
    let bad = ValidatedSegment::Call(
        json!({"type":"function_call","name":"read","arguments":"{}","call_id":"injected"}),
    );
    let segments = vec![
        ValidatedSegment::Text("early text".into()),
        function_item(),
        bad,
    ];
    assert!(publisher.complete(segments, &usage(), "stop").is_err());
}

fn refuses_unusable_reasons(publisher: &mut ToolResponse) {
    for reason in ["tool_calls", "unknown", ""] {
        assert!(
            publisher
                .complete(vec![function_item()], &usage(), reason)
                .is_err()
        );
    }
}

#[test]
fn publisher_invalid_late_item_reason_usage_and_bounds_are_atomic() {
    let mut publisher = ToolResponse::new("resp_atomic".into(), "native_fixture".into());
    refuses_late_invalid_item(&mut publisher);
    let opening = events(&publisher.beginning());
    assert_eq!(opening[0]["sequence_number"], 0);
    assert_eq!(opening[0]["response"]["output"], json!([]));
    refuses_unusable_reasons(&mut publisher);
    refuses_unusable_usage(&mut publisher);
    refuses_oversized_segment_lists(&mut publisher);
    let (ending, response) = publisher
        .complete(vec![function_item()], &usage(), "length")
        .unwrap();
    let ending = events(&ending);
    assert_eq!(ending[0]["sequence_number"], 2);
    assert_eq!(response["status"], "incomplete");
    assert_eq!(
        response["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(ending.last().unwrap()["type"], "response.incomplete");
}

#[test]
fn publisher_failure_is_sanitized_and_never_creates_a_tool_item() {
    let mut publisher = ToolResponse::new("resp_failed".into(), "native_fixture".into());
    let (ending, response) = publisher.failed("private model text must not appear");
    assert_eq!(response["error"]["code"], "runtime_generation_failed");
    assert_eq!(response["output"], json!([]));
    assert_eq!(
        events(&ending)
            .iter()
            .filter(|e| e["type"] == "response.failed")
            .count(),
        1
    );
    let (repeat, same) = publisher.failed("runtime_cancelled");
    assert!(repeat.is_empty());
    assert_eq!(same, response);
}

/// The conversation that replays a published response with the result of its call.
fn replay_input(body: &Value) -> Vec<Value> {
    let mut input = vec![json!({"role":"user","content":"read"})];
    input.extend(body["output"].as_array().unwrap().iter().cloned());
    input.push(json!({
        "type": "function_call_output",
        "call_id": body["output"][1]["call_id"],
        "output": "REPLAY_RESULT_LITERAL",
    }));
    input.push(json!({"role":"user","content":"continue"}));
    input
}

#[test]
fn published_standard_output_replays_exact_call_identity_with_result() {
    let mut publisher = ToolResponse::new("resp_replay".into(), "native_fixture".into());
    let (_, body) = publisher
        .complete(
            vec![
                ValidatedSegment::Text("I will read.".into()),
                function_item(),
            ],
            &usage(),
            "stop",
        )
        .unwrap();
    let mut req = request(vec![function("read")]);
    req["input"] = json!(replay_input(&body));
    let plan = prepare(&req).unwrap();
    assert!(plan.prompt.contains("I will read."));
    assert!(plan.prompt.contains("REPLAY_RESULT_LITERAL"));
    req["input"][1]["status"] = json!("in_progress");
    assert!(prepare(&req).is_err());
    req["input"][1]["status"] = json!("completed");
    req["input"][1]["content"][0]["annotations"] = json!([{"type":"unknown"}]);
    assert!(prepare(&req).is_err());
}
