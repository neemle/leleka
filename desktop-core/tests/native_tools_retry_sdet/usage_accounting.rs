//! Usage accounting across the attempts of a retry.

use crate::harness::{Behavior, Fixture, credential_child, sse};
use serde_json::{Value, json};

#[tokio::test]
async fn usage_accounting_sums_both_completed_attempts_before_publication() {
    if credential_child(
        "usage_accounting::usage_accounting_sums_both_completed_attempts_before_publication",
    ) {
        return;
    }
    let f = Fixture::new(Behavior::InvalidThenValid, true).await;
    let response = f.response(true).await;
    assert_eq!(response.status().as_u16(), 200);
    let raw = response.text().await.unwrap();
    assert!(!raw.contains("NEVER_PUBLISH_INVALID_LITERAL"));
    let events = sse(&raw);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 2);
    assert_eq!(
        events.last().unwrap()["response"]["usage"],
        json!({"input_tokens":22,"output_tokens":14,"total_tokens":36,"input_tokens_details":{"cached_tokens":0}})
    );
    assert_eq!(events.last().unwrap()["type"], "response.completed");
}

#[tokio::test]
async fn usage_accounting_single_completed_attempt_is_unchanged() {
    if credential_child("usage_accounting::usage_accounting_single_completed_attempt_is_unchanged")
    {
        return;
    }
    let f = Fixture::new(Behavior::ValidOnly, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 200);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
    assert_eq!(
        body["usage"],
        json!({"input_tokens":11,"output_tokens":7,"total_tokens":18,"input_tokens_details":{"cached_tokens":0}})
    );
    assert_eq!(body["status"], "completed");
}

async fn malformed_usage_refuses_without_regeneration(behavior: Behavior) {
    let f = Fixture::new(behavior, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 502);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "failed");
    assert_eq!(body["output"], json!([]));
    assert_eq!(body["usage"], Value::Null);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn usage_accounting_cached_greater_than_input_fences_retry() {
    if credential_child("usage_accounting::usage_accounting_cached_greater_than_input_fences_retry")
    {
        return;
    }
    malformed_usage_refuses_without_regeneration(Behavior::InvalidUsageCached).await;
}

#[tokio::test]
async fn usage_accounting_individual_total_overflow_fences_retry() {
    if credential_child("usage_accounting::usage_accounting_individual_total_overflow_fences_retry")
    {
        return;
    }
    malformed_usage_refuses_without_regeneration(Behavior::InvalidUsageTotal).await;
}

#[tokio::test]
async fn usage_accounting_aggregate_overflow_refuses_after_two_known_attempts() {
    if credential_child(
        "usage_accounting::usage_accounting_aggregate_overflow_refuses_after_two_known_attempts",
    ) {
        return;
    }
    let f = Fixture::new(Behavior::AggregateOverflow, true).await;
    let response = f.response(false).await;
    assert_eq!(response.status().as_u16(), 502);
    let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(body["status"], "failed");
    assert_eq!(body["output"], json!([]));
    assert_eq!(body["usage"], Value::Null);
    assert_eq!(f.facts.requests.lock().unwrap().len(), 2);
}
