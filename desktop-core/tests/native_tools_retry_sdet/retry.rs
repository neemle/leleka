//! The native tool retry: fresh identities, one public response and no replay after acceptance.

use crate::harness::{Behavior, Fixture, credential_child, sse};
use leleka_backend_api as api;
use serde_json::{Value, json};

fn assert_public_sequence(events: &[Value], id: &str) {
    for (sequence, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], sequence);
        assert_eq!(event["response_id"], id);
    }
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.created")
            .count(),
        1
    );
}

fn count_of(events: &[Value], kind: &str) -> usize {
    events.iter().filter(|e| e["type"] == kind).count()
}

fn assert_two_fresh_identical_requests(observed: &[api::GenerationRequest]) {
    assert_eq!(observed.len(), 2);
    assert_ne!(observed[0].request_id, observed[1].request_id);
    for request in observed.iter() {
        uuid::Uuid::parse_str(&request.request_id).unwrap();
    }
    assert_eq!(observed[0].prompt, observed[1].prompt);
    assert_eq!(observed[0].max_output_tokens, observed[1].max_output_tokens);
}

fn assert_single_function_call_terminal(events: &[Value], id: &str) {
    let terminal = &events.last().unwrap()["response"];
    assert_eq!(terminal["id"], id);
    assert_eq!(terminal["status"], "completed");
    assert_eq!(terminal["output"].as_array().unwrap().len(), 1);
    let call = &terminal["output"][0];
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["name"], "read");
    assert_eq!(
        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
        json!({"path":"fixture"})
    );
    assert_eq!(count_of(events, "response.output_item.added"), 1);
    assert!(
        events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added")
            .all(|e| e["item"]["call_id"] == call["call_id"])
    );
}

#[tokio::test]
async fn completed_invalid_then_valid_uses_two_fresh_ids_one_public_response() {
    if credential_child(
        "retry::completed_invalid_then_valid_uses_two_fresh_ids_one_public_response",
    ) {
        return;
    }
    let f = Fixture::new(Behavior::InvalidThenValid, true).await;
    let response = f.response(true).await;
    assert_eq!(response.status().as_u16(), 200);
    let raw = response.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    assert!(!raw.contains("absent"));
    assert!(!raw.contains("response.output_text.delta"));
    let events = sse(&raw);
    let observed = f.facts.requests.lock().unwrap();
    assert_two_fresh_identical_requests(&observed);
    let id = format!("resp_{}", observed[0].request_id.replace('-', ""));
    assert_public_sequence(&events, &id);
    assert_eq!(count_of(&events, "response.completed"), 1);
    assert_eq!(count_of(&events, "response.failed"), 0);
    assert_single_function_call_terminal(&events, &id);
}

#[tokio::test]
async fn twice_completed_invalid_has_one_failure_and_no_third_attempt() {
    if credential_child("retry::twice_completed_invalid_has_one_failure_and_no_third_attempt") {
        return;
    }
    let f = Fixture::new(Behavior::TwiceInvalid, true).await;
    let raw = f.response(true).await.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    let events = sse(&raw);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 2);
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.failed")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added")
            .count(),
        0
    );
    assert_eq!(
        events.last().unwrap()["response"]["error"]["code"],
        "tool_retry_exhausted"
    );
    assert_eq!(events.last().unwrap()["response"]["output"], json!([]));
}

#[tokio::test]
async fn accepted_backend_failure_never_regenerates_or_publishes_buffered_text() {
    if credential_child(
        "retry::accepted_backend_failure_never_regenerates_or_publishes_buffered_text",
    ) {
        return;
    }
    let f = Fixture::new(Behavior::AcceptedFailure, true).await;
    let raw = f.response(true).await.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    assert!(!raw.contains("NEVER_PUBLISH_PRIVATE_FAILURE"));
    let events = sse(&raw);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.failed")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added")
            .count(),
        0
    );
    assert_eq!(events.last().unwrap()["response"]["output"], json!([]));
}

#[tokio::test]
async fn accepted_producer_eof_without_terminal_never_retries() {
    if credential_child("retry::accepted_producer_eof_without_terminal_never_retries") {
        return;
    }
    let f = Fixture::new(Behavior::MissingTerminal, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 502);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "failed");
    assert_eq!(body["output"], json!([]));
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn default_off_tool_adapter_refuses_before_backend_generation() {
    if credential_child("retry::default_off_tool_adapter_refuses_before_backend_generation") {
        return;
    }
    let f = Fixture::new(Behavior::InvalidThenValid, false).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 400);
    assert!(f.facts.requests.lock().unwrap().is_empty());
}
