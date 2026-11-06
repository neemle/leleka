//! The input_items listing, its query validation and the input token count.

use super::super::*;
use super::fixtures::test_tokenizer;
use crate::app::ModelView;
use axum::body::to_bytes;
use axum::extract::State;
use std::fs;

#[test]
fn input_items_paginate_without_mutating_prompt_history() {
    let mut history = ResponseHistory::default();
    let input = json!([
        {"role":"user","content":"exact text"},
        {"type":"function_call","id":"client_id","call_id":"call_exact","namespace":"files","name":"read","arguments":"{\"x\": 1}"},
        {"type":"function_call_output","id":"client_id","call_id":"call_exact","output":"exact result"}
    ]);
    let response = json!({"id":"resp_page","model":"model","output":[{"type":"message","role":"assistant","content":"new answer"}]});
    history
        .insert("resp_page", "model", &input, &response)
        .unwrap();
    let entry = &history.entries["resp_page"];
    let original = entry.transcript.clone();
    let desc = entry
        .input_page("resp_page", &InputItemsQuery::default())
        .unwrap();
    assert_eq!(desc["data"].as_array().unwrap().len(), 3);
    assert_eq!(desc["data"][0]["output"], "exact result");
    assert_eq!(desc["data"][1]["arguments"], "{\"x\": 1}");
    assert_eq!(desc["data"][1]["namespace"], "files");
    assert_eq!(desc["data"][1]["call_id"], "call_exact");
    assert_ne!(desc["data"][0]["id"], desc["data"][1]["id"]);
    let first = entry
        .input_page(
            "resp_page",
            &InputItemsQuery::parse(Some("order=asc&limit=1")).unwrap(),
        )
        .unwrap();
    assert_eq!(first["data"][0]["content"][0]["text"], "exact text");
    assert_eq!(first["has_more"], true);
    let after = first["last_id"].as_str().unwrap();
    let page = entry
        .input_page(
            "resp_page",
            &InputItemsQuery::parse(Some(&format!("order=asc&after={after}"))).unwrap(),
        )
        .unwrap();
    assert_eq!(page["data"].as_array().unwrap().len(), 2);
    assert_eq!(page["has_more"], false);
    let empty = entry
        .input_page(
            "resp_page",
            &InputItemsQuery::parse(Some(&format!("after={after}"))).unwrap(),
        )
        .unwrap();
    assert_eq!(empty["data"], json!([]));
    assert!(empty["first_id"].is_null() && empty["last_id"].is_null());
    assert_eq!(empty["has_more"], false);
    for cursor in [
        "input_resp_other_0",
        "input_resp_page_3",
        "input_resp_page_00",
    ] {
        assert!(
            entry
                .input_page(
                    "resp_page",
                    &InputItemsQuery::parse(Some(&format!("after={cursor}"))).unwrap()
                )
                .is_err()
        );
    }
    assert_eq!(entry.transcript, original);
    assert_eq!(entry.response, response);
}

#[test]
fn input_items_query_rejects_ambiguous_or_unsupported_options() {
    for query in [
        "limit=0",
        "limit=101",
        "limit=-1",
        "limit=x",
        "limit=1&limit=2",
        "order=asc&order=desc",
        "order=ASC",
        "after=",
        "after=a&after=b",
        "include=reasoning.encrypted_content",
        "stream=true",
    ] {
        assert!(InputItemsQuery::parse(Some(query)).is_err(), "{query}");
    }
    for query in [
        "",
        "limit=100",
        "order=desc",
        "order=asc&limit=1&after=input_resp_0",
    ] {
        assert!(InputItemsQuery::parse(Some(query)).is_ok(), "{query}");
    }
}

#[tokio::test]
async fn input_count_requires_tokenizer_but_not_worker_or_generation_channel() {
    let state = AppState::default();
    let body = json!({"model":"fixture", "input":"Hello", "reasoning":{"effort":"none"}});
    let missing = count_input_tokens(State(state.clone()), Ok(Json(body.clone()))).await;
    assert_eq!(missing.status(), StatusCode::NOT_IMPLEMENTED);
    let (tokenizer, root) = test_tokenizer();
    let state = AppState {
        model: ModelView {
            tokenizer: Some(tokenizer),
            ..state.model
        },
        ..state
    };
    let response = count_input_tokens(State(state.clone()), Ok(Json(body))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(value["object"], "response.input_tokens");
    assert!(value["input_tokens"].as_u64().unwrap() > 0);
    assert!(state.services.responses.count().await == 0);
    assert_eq!(state.lifecycle.snapshot().generation_jobs, 0);
    fs::remove_dir_all(root).unwrap();
}
