//! Unit tests of the request monitor: the captured request, the streams and whole responses of the three dialects,
//! usage and failure events, bounded text, eviction by retention, and the disabled monitor.

use super::*;

fn record() -> Shared {
    RequestMonitor::new(true).begin(
        "/v1/chat/completions",
        br#"{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
    )
}

#[test]
fn the_request_is_captured_as_pretty_json_with_its_model_and_stream_flag() {
    let monitor = RequestMonitor::new(true);
    let shared = monitor.begin(
        "/v1/responses",
        br#"{"model":"qwen","stream":false,"text":{"format":{"type":"json_object"}},"input":"hi"}"#,
    );
    let r = shared.lock().unwrap();
    assert_eq!(
        (r.model.clone(), r.stream, r.state),
        (json!("qwen"), false, "queued")
    );
    assert_eq!(r.response_format, json!("json_object"));
    assert!(r.input.contains("\"input\": \"hi\""), "{}", r.input);
    assert_eq!(r.id.len(), 12);
    // a body that is not JSON is kept as text
    let other = monitor.begin("/v1/responses", b"not json");
    assert_eq!(other.lock().unwrap().input, "not json");
}

#[test]
fn chat_anthropic_and_responses_streams_are_read() {
    let shared = record();
    let mut r = shared.lock().unwrap();
    r.absorb_event(&json!({"choices": [{"delta": {"content": "Hel"}}]}));
    assert_eq!(r.state, "generating");
    assert!(r.first_token_s.is_some());
    r.absorb_event(&json!({
        "choices": [{"delta": {"content": "lo", "reasoning_content": "think"}}],
        "usage": {"completion_tokens": 2}
    }));
    r.absorb_event(
        &json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "!"}}),
    );
    r.absorb_event(&json!({
        "type": "content_block_delta",
        "delta": {"type": "thinking_delta", "thinking": "+"}
    }));
    r.absorb_event(&json!({"type": "response.output_text.delta", "delta": "?"}));
    r.absorb_event(&json!({"type": "response.reasoning_text.delta", "delta": "-"}));
    assert_eq!(
        (r.output.as_str(), r.reasoning.as_str()),
        ("Hello!?", "think+-")
    );
    assert_eq!(r.usage, Some(json!({"completion_tokens": 2})));
    usage_and_failure_events_are_read(&mut r);
}

fn usage_and_failure_events_are_read(r: &mut Record) {
    r.absorb_event(&json!({
        "type": "message_start",
        "message": {"usage": {"input_tokens": 9, "output_tokens": 1}}
    }));
    r.absorb_event(&json!({"type": "message_delta", "usage": {"output_tokens": 7}}));
    assert_eq!(
        r.usage,
        Some(json!({"input_tokens": 9, "output_tokens": 7}))
    );
    r.absorb_event(&json!({
        "type": "response.completed",
        "response": {"usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}}
    }));
    assert_eq!(r.usage.as_ref().unwrap()["total_tokens"], 7);
    r.absorb_event(&json!({
        "type": "response.failed",
        "response": {"error": {"message": "boom"}}
    }));
    assert_eq!(r.error, Some(json!({"message": "boom"})));
    r.settle(None);
    assert_eq!(r.state, "error");
}

/// A whole reply in each dialect, with the output and reasoning text that `absorb_response` must read from it.
fn three_dialect_bodies() -> [(serde_json::Value, &'static str, &'static str); 3] {
    let chat = json!({
        "choices": [{"message": {"content": "A", "reasoning_content": "r"}}],
        "usage": {"completion_tokens": 1},
    });
    let messages = json!({
        "type": "message",
        "content": [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": "B"}],
        "usage": {"output_tokens": 1},
    });
    let responses = json!({"object": "response", "output": [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "x"}], "summary": [{"text": "y"}]},
        {"type": "message", "content": [{"type": "output_text", "text": "C"}]}], "usage": {"output_tokens": 3}});
    [
        (chat, "A", "r"),
        (messages, "B", "t"),
        (responses, "C", "xy"),
    ]
}

#[test]
fn whole_responses_of_the_three_dialects_are_read() {
    for (body, output, reasoning) in three_dialect_bodies() {
        let shared = record();
        let mut r = shared.lock().unwrap();
        r.absorb_response(&body);
        r.settle(None);
        assert_eq!(
            (r.output.as_str(), r.reasoning.as_str(), r.state),
            (output, reasoning, "completed")
        );
        assert_eq!(
            serde_json::from_str::<Value>(r.response.as_ref().unwrap()).unwrap(),
            body
        );
        assert!(r.usage.is_some());
    }
}

#[test]
fn an_http_error_or_a_dropped_stream_is_not_a_success() {
    let shared = record();
    let mut r = shared.lock().unwrap();
    r.http_status = Some(429);
    r.settle(None);
    assert_eq!(r.state, "error");
    let shared = record();
    let mut r = shared.lock().unwrap();
    r.http_status = Some(200);
    r.settle(Some("disconnected"));
    assert_eq!((r.state, r.outcome), ("disconnected", Some("disconnected")));
    // settling twice keeps the first verdict
    r.settle(None);
    assert_eq!(r.state, "disconnected");
}

#[test]
fn captured_text_is_bounded_and_flagged_at_a_character_boundary() {
    let shared = record();
    let mut r = shared.lock().unwrap();
    let big = "é".repeat(CAP);
    r.add_output(Some(&big));
    r.add_output(Some("more"));
    assert!(r.output.len() <= CAP && r.output_truncated);
    assert!(r.output.chars().all(|c| c == 'é'));
    let monitor = RequestMonitor::new(true);
    let body = format!("{{\"input\":\"{}\"}}", "x".repeat(CAP + 100));
    let huge = monitor.begin("/v1/responses", body.as_bytes());
    let huge = huge.lock().unwrap();
    assert_eq!(huge.input.len(), CAP);
    assert!(huge.input_truncated);
}

#[test]
fn retention_evicts_the_oldest_and_summaries_leave_the_payload_out() {
    let monitor = RequestMonitor::new(true);
    let first = monitor.begin("/v1/messages", br#"{"messages":[]}"#);
    let first_id = first.lock().unwrap().id.clone();
    for _ in 0..RETENTION {
        monitor.begin("/v1/messages", br#"{"messages":[]}"#);
    }
    assert_eq!(monitor.summaries().len(), RETENTION);
    assert!(monitor.detail(&first_id).is_none());
    let newest = monitor.summaries().remove(0);
    for payload in ["input", "output", "reasoning", "response"] {
        assert!(newest.get(payload).is_none(), "{payload}");
    }
    let detail = monitor.detail(newest["id"].as_str().unwrap()).unwrap();
    assert!(detail.get("input").is_some() && detail.get("output").is_some());
    assert!(newest["queue_s"].is_null() && newest["load_s"].is_null());
}

#[test]
fn a_disabled_monitor_keeps_nothing() {
    let monitor = RequestMonitor::default();
    assert!(!monitor.enabled());
    assert!(monitor.summaries().is_empty());
}
