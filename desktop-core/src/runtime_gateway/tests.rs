//! Unit tests of the runtime gateway: refusal of tools, state and out-of-contract sampling, forwarding of the full
//! sampling contract, and the event-stream lifecycle (one terminal, ordered parts, unadvertised tool, finish reason).

use super::*;
#[test]
fn runtime_gateway_refuses_tools_state_and_out_of_contract_sampling() {
    for extra in [
        json!({"temperature":2.5}),
        json!({"temperature":0.1234}),
        json!({"top_p":1.5}),
        json!({"top_k":1.5}),
        json!({"seed":-1}),
        json!({"repetition_penalty":0}),
        json!({"stop":["x"]}),
        json!({"tools":[{"type":"function","name":"run"}]}),
        json!({"previous_response_id":"resp_x"}),
        json!({"store":true}),
        json!({"max_output_tokens":0}),
    ] {
        let mut value = json!({"model":"native","input":"hello"});
        value.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        assert!(render(&value).is_err());
    }
    let (prompt, limit, greedy) =
        render(&json!({"model":"native","input":"hello","max_output_tokens":2,"store":false})).unwrap();
    assert_eq!(limit, 2);
    assert_eq!(greedy, FixedPoint::default());
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}
#[test]
fn runtime_gateway_forwards_the_full_sampling_contract_to_the_runtime_request() {
    let (_, _, fixed) = render(&json!({
        "model":"native","input":"hello","temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,
        "repetition_penalty":1.1,"frequency_penalty":0.25,"presence_penalty":-0.5,
        "penalty_last_n":128,"seed":42
    }))
    .unwrap();
    let mut request = proto::GenerateRequest::default();
    crate::runtime_sampling::apply(&mut request, &fixed);
    assert_eq!(request.temperature_milli, 700);
    assert_eq!(request.top_p_micro, Some(900_000));
    assert_eq!(request.top_k, Some(40));
    assert_eq!(request.min_p_micro, Some(50_000));
    assert_eq!(request.repetition_penalty_micro, Some(1_100_000));
    assert_eq!(request.frequency_penalty_micro, Some(250_000));
    assert_eq!(request.presence_penalty_micro, Some(-500_000));
    assert_eq!(request.penalty_last_n, Some(128));
    assert_eq!(request.seed, Some(42));
    let backend = crate::runtime_sampling::to_backend(&request).unwrap();
    assert_eq!(backend.top_p_micro, Some(900_000));
    assert_eq!(backend.seed, Some(42));
    request.top_p_micro = Some(1_000_001);
    assert!(crate::runtime_sampling::to_backend(&request).is_err());
}
fn trace() -> Trace {
    Trace {
        id: "resp_test".into(),
        model: "native".into(),
        text: String::new(),
        usage: proto::Usage::default(),
        sequence: 0,
    }
}
fn text_frame(text: &str) -> proto::GenerationFrame {
    proto::GenerationFrame {
        payload: Some(proto::generation_frame::Payload::Text(proto::TextDelta { text: text.into() })),
        ..Default::default()
    }
}

fn length_terminal_frame() -> proto::GenerationFrame {
    proto::GenerationFrame {
        payload: Some(proto::generation_frame::Payload::Terminal(proto::Terminal {
            state: 1,
            reason: "length".into(),
            usage: Some(proto::Usage { input_tokens: 3, output_tokens: 2, reused_input_tokens: 0 }),
            ..Default::default()
        })),
        ..Default::default()
    }
}

/// The JSON `data:` payload of every server-sent event.
fn parse_events(events: &[Bytes]) -> Vec<Value> {
    events
        .iter()
        .map(|b| {
            serde_json::from_str::<Value>(
                std::str::from_utf8(b).unwrap().lines().find_map(|l| l.strip_prefix("data: ")).unwrap(),
            )
            .unwrap()
        })
        .collect()
}

fn assert_lifecycle_kinds(parsed: &[Value]) {
    let kinds = parsed.iter().map(|v| v["type"].as_str().unwrap()).collect::<Vec<_>>();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.incomplete"
        ]
    );
}

#[test]
fn runtime_gateway_sse_lifecycle_has_one_terminal_and_ordered_parts() {
    let mut trace = trace();
    let mut events = trace.beginning();
    events.extend(trace.frame(text_frame("ok")).unwrap());
    events.extend(trace.frame(length_terminal_frame()).unwrap());
    let parsed = parse_events(&events);
    assert_lifecycle_kinds(&parsed);
    for (i, event) in parsed.iter().enumerate() {
        assert_eq!(event["sequence_number"], i);
    }
    assert_eq!(parsed.last().unwrap()["response"]["output"][0]["content"][0]["text"], "ok");
    assert_eq!(parsed.last().unwrap()["response"]["usage"]["total_tokens"], 5);
}
#[test]
fn runtime_gateway_unadvertised_tool_is_terminal_failure_not_success() {
    let mut trace = trace();
    assert!(
        trace
            .frame(proto::GenerationFrame {
                payload: Some(proto::generation_frame::Payload::Tool(proto::ToolCallDelta::default())),
                ..Default::default()
            })
            .is_err()
    );
    let failure = trace.interrupted();
    assert!(std::str::from_utf8(&failure).unwrap().starts_with("event: response.failed\n"));
    assert!(!std::str::from_utf8(&failure).unwrap().contains("response.completed"));
}
#[test]
fn runtime_gateway_terminal_without_advertised_text_finish_is_refused() {
    for reason in ["tool_calls", "unknown", ""] {
        assert!(
            trace()
                .frame(proto::GenerationFrame {
                    payload: Some(proto::generation_frame::Payload::Terminal(proto::Terminal {
                        state: 1,
                        reason: reason.into(),
                        ..Default::default()
                    })),
                    ..Default::default()
                })
                .is_err()
        );
    }
}

#[test]
fn a_runtime_serves_the_pinned_model_its_configured_digest_names() {
    let flash_next = leleka_runtime::backend::pinned_model_descriptor();
    let found = model_control::pinned_descriptor_of(&flash_next.artifact_digest).expect("the original model is pinned");
    assert_eq!(found.artifact_digest, flash_next.artifact_digest);
    let digests = leleka_runtime::backend::pinned_model_descriptors().map(|d| d.artifact_digest);
    assert_eq!(digests.len(), 2);
    for digest in &digests {
        assert_eq!(
            &model_control::pinned_descriptor_of(digest).expect("every pinned model is found").artifact_digest,
            digest
        );
    }
    assert!(model_control::pinned_descriptor_of("sha256:00").is_none());
}
