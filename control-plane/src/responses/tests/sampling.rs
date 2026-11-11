//! Sampling and reasoning controls: engine default, forwarding of every Original generation field, range refusal.

use super::super::*;
use super::fixtures::{make_request, test_identity, test_tokenizer, usage};
use super::live::{done, ready_state};
use crate::wire::Done;
use axum::body::to_bytes;
use axum::extract::State;
use std::fs;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

#[test]
fn response_reports_the_engines_greedy_default_sampling() {
    for (extra, temperature) in [(json!({}), 0.0), (json!({"temperature":0.6}), 0.6)] {
        let request = make_request(extra);
        let trace = ResponseTrace::build(
            &request,
            &[OutputItem::Text {
                deltas: vec!["OK".into()],
            }],
            usage(),
            test_identity("resp_sampling"),
        )
        .unwrap();
        assert_eq!(trace.response["temperature"], temperature);
    }
}

/// Hands the events to the command's result channel; a refused or closed receiver is not an error here.
async fn answer_ignoring_errors(result: GenerationResult, events: Vec<Event>) {
    match result {
        GenerationResult::Buffered(result) => {
            let _ = result.send(Ok(events));
        }
        GenerationResult::Streaming(sender) => {
            for event in events {
                let _ = sender.send(Ok(event)).await;
            }
        }
        GenerationResult::Finished => {}
    }
}

/// A fake worker that answers "OK" to one command and returns the `Generate` it was handed.
fn spawn_capturing_worker(
    mut receiver: mpsc::Receiver<GenerationCommand>,
) -> JoinHandle<Option<Generate>> {
    tokio::spawn(async move {
        let command: GenerationCommand = receiver.recv().await?;
        let request = command.request.clone();
        let prompt_tokens = command.request.token_ids.len() as u64;
        let finished = Done {
            reused: Some(0),
            ..done(2, prompt_tokens, Finish::Stop)
        };
        let events = vec![Event::Token(79), Event::Token(75), Event::Done(finished)];
        answer_ignoring_errors(command.result, events).await;
        Some(request)
    })
}

/// Run one request through `route` against a fake worker and return the `Generate` it was handed.
async fn captured_generate<F, Fut>(
    settings: crate::settings::Settings,
    body: Value,
    route: F,
) -> (StatusCode, Option<Generate>)
where
    F: FnOnce(State<AppState>, Result<Json<Value>, axum::extract::rejection::JsonRejection>) -> Fut,
    Fut: std::future::Future<Output = Response>,
{
    let (tokenizer, root) = test_tokenizer();
    let (mut state, receiver) = ready_state(&tokenizer).await;
    state.services.settings = Arc::new(settings);
    let worker = spawn_capturing_worker(receiver);
    let response = route(State(state), Ok(Json(body))).await;
    let status = response.status();
    let _ = to_bytes(response.into_body(), usize::MAX).await;
    // A request refused before the queue never reaches the worker; any other answer (even an
    // error about the fake worker's output) means the worker was handed the request.
    let generate = if matches!(
        status,
        StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND | StatusCode::NOT_IMPLEMENTED
    ) {
        worker.abort();
        None
    } else {
        worker.await.unwrap()
    };
    fs::remove_dir_all(root).unwrap();
    (status, generate)
}

fn all_sampling_fields() -> Value {
    json!({"temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05,
        "repetition_penalty": 1.1, "frequency_penalty": 0.25, "presence_penalty": 0.5,
        "penalty_last_n": 128, "seed": 42,
        "strata_tune": {"pcie_frac": 0.0, "spec_min_p": 0.25}, "experimental_speed_projection": false})
}

const FULL_KEYS: &str = concat!(
    " temperature=0.7 top_p=0.9 top_k=40 min_p=0.05 penalty_repeat=1.1 penalty_freq=0.25 penalty_present=0.5",
    " penalty_last_n=128 seed=42 pcie_frac=0.0 spec_min_p=0.25 cvec=0"
);

fn merge(mut base: Value, extra: Value) -> Value {
    base.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    base
}

#[tokio::test]
async fn responses_forward_every_original_gen_field() {
    for stream in [false, true] {
        let body = merge(
            json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}, "stream": stream}),
            all_sampling_fields(),
        );
        let (status, generate) = captured_generate(Default::default(), body, create).await;
        assert_eq!(status, StatusCode::OK);
        let line = generate.unwrap().line().unwrap();
        assert!(
            line.starts_with(&format!("GEN 32768{FULL_KEYS} ")),
            "{line}"
        );
    }
}

#[tokio::test]
async fn chat_completions_forward_penalties_and_extensions() {
    let body = merge(
        json!({"model": "strata-local", "messages": [{"role": "user", "content": "Hello"}]}),
        all_sampling_fields(),
    );
    let (status, generate) = captured_generate(Default::default(), body, crate::chat::create).await;
    assert_eq!(status, StatusCode::OK);
    let line = generate.unwrap().line().unwrap();
    assert!(
        line.starts_with(&format!("GEN 32768{FULL_KEYS} ")),
        "{line}"
    );
}

#[tokio::test]
async fn messages_forward_anthropic_top_k_and_extensions() {
    let body = json!({"model": "strata-local", "max_tokens": 64,
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.5, "top_p": 0.8, "top_k": 30, "seed": 9, "repetition_penalty": 1.2});
    let (status, generate) =
        captured_generate(Default::default(), body, crate::messages::create).await;
    assert_eq!(status, StatusCode::OK);
    let line = generate.unwrap().line().unwrap();
    assert!(
        line.starts_with(
            "GEN 64 temperature=0.5 top_p=0.8 top_k=30 penalty_repeat=1.2 penalty_last_n=64 seed=9 "
        ),
        "{line}"
    );
}

#[tokio::test]
async fn out_of_range_sampling_is_refused_before_the_worker() {
    for bad in [
        json!({"temperature": 2.5}),
        json!({"top_p": 1.5}),
        json!({"top_k": -1}),
        json!({"min_p": 1.5}),
        json!({"repetition_penalty": 0}),
        json!({"frequency_penalty": 3}),
        json!({"presence_penalty": -3}),
        json!({"penalty_last_n": -1}),
        json!({"seed": -1}),
        json!({"strata_tune": {"pcie_frac": 2}}),
        json!({"strata_tune": {"unknown": 1}}),
        json!({"reasoning_budget_tokens": "many"}),
    ] {
        let body = merge(
            json!({"model": "strata-local", "input": "Hello"}),
            bad.clone(),
        );
        let (status, generate) = captured_generate(Default::default(), body, create).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        assert!(generate.is_none());
    }
}

/// A request that thinks (effort `high`) plus `extra` fields.
fn thinking_body(extra: Value) -> Value {
    let base = json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "high"}});
    merge(base, extra)
}

async fn assert_budget_reaches_the_worker() {
    let body = thinking_body(json!({"reasoning_budget_tokens": 20}));
    let (_, generate) = captured_generate(Default::default(), body, create).await;
    let plan = generate.unwrap().reasoning.expect("a plan");
    assert_eq!(plan.budget, 20);
    assert!(!plan.wrap_up.is_empty());
    assert_eq!(
        plan.stop_ids,
        vec![257],
        "<|im_end|> of the test vocabulary"
    );
    assert_eq!((plan.token_bytes)(79), b"O".to_vec());
}

/// Thinking off, a zero budget, or no budget at all: no plan.
async fn assert_no_plan_without_a_budget() {
    let no_thinking = merge(
        json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}}),
        json!({"reasoning_budget_tokens": 20}),
    );
    let zero = thinking_body(json!({"reasoning_budget_tokens": 0}));
    for body in [no_thinking, zero, thinking_body(json!({}))] {
        let (_, generate) = captured_generate(Default::default(), body, create).await;
        assert!(generate.unwrap().reasoning.is_none());
    }
}

/// The config's default applies, and a request can switch it off.
async fn assert_config_default_budget() {
    let settings = crate::settings::Settings::default().with_reasoning_budget(Some(json!(50)));
    let (_, generate) = captured_generate(settings, thinking_body(json!({})), create).await;
    assert_eq!(generate.unwrap().reasoning.unwrap().budget, 50);
    let settings = crate::settings::Settings::default().with_reasoning_budget(Some(json!(50)));
    let body = thinking_body(json!({"reasoning_budget_tokens": 0}));
    let (_, generate) = captured_generate(settings, body, create).await;
    assert!(generate.unwrap().reasoning.is_none());
}

#[tokio::test]
async fn reasoning_budget_reaches_the_worker_only_when_thinking_is_on() {
    assert_budget_reaches_the_worker().await;
    assert_no_plan_without_a_budget().await;
    assert_config_default_budget().await;
}

async fn assert_config_defaults_fill_the_gaps(body: &Value) {
    use leleka_serving_policy::shared::sampling_defaults_from_config;
    let config =
        sampling_defaults_from_config(&json!({"temperature": 0.3, "min_p": 0.1, "top_k": 10}))
            .unwrap();
    let settings = crate::settings::Settings::new(config);
    settings
        .set_shared(&json!({"temperature": 0.9, "seed": 4, "max_tokens": 77}))
        .unwrap();
    let (_, generate) = captured_generate(settings, body.clone(), create).await;
    let generate = generate.unwrap();
    assert_eq!(generate.max_new, 77);
    assert!(
        generate
            .line()
            .unwrap()
            .starts_with("GEN 77 temperature=0.9 top_k=10 min_p=0.1 seed=4 "),
        "{}",
        generate.line().unwrap()
    );
}

/// The request wins, and an explicit 0 stays greedy.
async fn assert_request_wins_over_defaults(body: Value) {
    let settings = crate::settings::Settings::default();
    settings
        .set_shared(&json!({"temperature": 0.9, "max_tokens": 77}))
        .unwrap();
    let body = merge(body, json!({"temperature": 0, "max_output_tokens": 5}));
    let (_, generate) = captured_generate(settings, body, create).await;
    assert_eq!(
        generate
            .unwrap()
            .line()
            .unwrap()
            .split(' ')
            .take(2)
            .collect::<Vec<_>>(),
        ["GEN", "5"]
    );
}

#[tokio::test]
async fn server_defaults_fill_what_the_request_leaves_out() {
    let body = json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}});
    assert_config_defaults_fill_the_gaps(&body).await;
    assert_request_wins_over_defaults(body).await;
}
