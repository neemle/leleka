//! Sampling and reasoning controls: engine default, forwarding of every Original generation field, range refusal.

use super::super::*;
use super::fixtures::{make_request, test_tokenizer, usage};
use crate::adapters::ChannelEngine;
use crate::wire::Done;
use axum::body::to_bytes;
use axum::extract::State;
use std::fs;
use std::sync::Arc;
use tokio::sync::mpsc;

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
            "resp_sampling",
            1,
            2,
        )
        .unwrap();
        assert_eq!(trace.response["temperature"], temperature);
    }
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
    let (sender, mut receiver) = mpsc::channel(1);
    let mut state = AppState::default();
    state.engine.worker.write().await.state = WorkerState::Ready;
    state.model.tokenizer = Some(tokenizer);
    state.engine.client = Some(ChannelEngine::shared(sender));
    state.services.settings = Arc::new(settings);
    let worker = tokio::spawn(async move {
        let command: GenerationCommand = receiver.recv().await?;
        let request = command.request.clone();
        let prompt_tokens = command.request.token_ids.len() as u64;
        let events = vec![
            Event::Token(79),
            Event::Token(75),
            Event::Done(Done {
                generated: 2,
                prompt_tokens,
                prompt_ms: 1.0,
                decode_ms: 2.0,
                finish: Finish::Stop,
                drafts_accepted: None,
                drafts_offered: None,
                reused: Some(0),
                expert_hits: None,
                expert_lookups: None,
            }),
        ];
        match command.result {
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
        Some(request)
    });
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

const FULL_KEYS: &str = " temperature=0.7 top_p=0.9 top_k=40 min_p=0.05 penalty_repeat=1.1 penalty_freq=0.25 penalty_present=0.5 penalty_last_n=128 seed=42 pcie_frac=0.0 spec_min_p=0.25 cvec=0";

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

#[tokio::test]
async fn reasoning_budget_reaches_the_worker_only_when_thinking_is_on() {
    let thinking = |extra: Value| {
        merge(
            json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "high"}}),
            extra,
        )
    };
    let (_, generate) = captured_generate(
        Default::default(),
        thinking(json!({"reasoning_budget_tokens": 20})),
        create,
    )
    .await;
    let plan = generate.unwrap().reasoning.expect("a plan");
    assert_eq!(plan.budget, 20);
    assert!(!plan.wrap_up.is_empty());
    assert_eq!(
        plan.stop_ids,
        vec![257],
        "<|im_end|> of the test vocabulary"
    );
    assert_eq!((plan.token_bytes)(79), b"O".to_vec());
    // Thinking off, a zero budget, or no budget at all: no plan.
    for body in [
        merge(
            json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}}),
            json!({"reasoning_budget_tokens": 20}),
        ),
        thinking(json!({"reasoning_budget_tokens": 0})),
        thinking(json!({})),
    ] {
        let (_, generate) = captured_generate(Default::default(), body, create).await;
        assert!(generate.unwrap().reasoning.is_none());
    }
    // The config's default applies, and a request can switch it off.
    let settings = crate::settings::Settings::default().with_reasoning_budget(Some(json!(50)));
    let (_, generate) = captured_generate(settings, thinking(json!({})), create).await;
    assert_eq!(generate.unwrap().reasoning.unwrap().budget, 50);
    let settings = crate::settings::Settings::default().with_reasoning_budget(Some(json!(50)));
    let (_, generate) = captured_generate(
        settings,
        thinking(json!({"reasoning_budget_tokens": 0})),
        create,
    )
    .await;
    assert!(generate.unwrap().reasoning.is_none());
}

#[tokio::test]
async fn server_defaults_fill_what_the_request_leaves_out() {
    use leleka_serving_policy::shared::sampling_defaults_from_config;
    let config =
        sampling_defaults_from_config(&json!({"temperature": 0.3, "min_p": 0.1, "top_k": 10}))
            .unwrap();
    let settings = crate::settings::Settings::new(config);
    settings
        .set_shared(&json!({"temperature": 0.9, "seed": 4, "max_tokens": 77}))
        .unwrap();
    let body = json!({"model": "strata-local", "input": "Hello", "reasoning": {"effort": "none"}});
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
    // The request wins, and an explicit 0 stays greedy.
    let settings = crate::settings::Settings::default();
    settings
        .set_shared(&json!({"temperature": 0.9, "max_tokens": 77}))
        .unwrap();
    let (_, generate) = captured_generate(
        settings,
        merge(body, json!({"temperature": 0, "max_output_tokens": 5})),
        create,
    )
    .await;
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
