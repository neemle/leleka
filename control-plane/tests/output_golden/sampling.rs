//! What the worker is asked for: the sampling of the request after the server defaults and the model's limit.

use std::sync::Arc;

use axum::{Json, extract::State};
use leleka_sampler_ref::RequestSampling;
use leleka_serving_policy::shared::ConfigSampling;
use serde_json::{Value, json};
use leleka_control_plane::{responses::create, settings::Settings};

use crate::{
    ONE_AT_A_TIME,
    capture::{answer_once, capture, payload, ready_state},
    script::worker_events,
    vocab::Codecs,
};

/// The server defaults of the test: every sampler set.
fn busy_defaults() -> ConfigSampling {
    let sampling = RequestSampling {
        top_k: Some(20),
        min_p: Some(0.05),
        repetition_penalty: Some(1.1),
        frequency_penalty: Some(0.1),
        presence_penalty: Some(0.2),
        penalty_last_n: Some(64),
        ..Default::default()
    };
    ConfigSampling {
        sampling,
        ..Default::default()
    }
}

/// The answer to a request of a case, with `extra` in its body and `defaults` as the server's sampling defaults, and
/// the sampling the worker was asked for.
async fn ask(
    name: &str,
    extra: Value,
    defaults: Option<ConfigSampling>,
) -> (String, RequestSampling) {
    let codecs = Codecs::new();
    let case = crate::cases()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap();
    let (mut state, received) = ready_state(&codecs, case.gptoss).await;
    if let Some(defaults) = defaults {
        state.services.settings = Arc::new(Settings::new(defaults));
    }
    let worker = answer_once(received, worker_events(&case, &codecs));
    let mut body = payload(&case, false);
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let text = capture(create(State(state), Ok(Json(body))).await).await;
    (text, worker.await.unwrap())
}

/// gpt-oss takes temperature, top_p and seed: the server defaults for the other samplers do not reach its worker.
#[tokio::test(flavor = "multi_thread")]
async fn the_server_defaults_of_samplers_gptoss_lacks_do_not_reach_its_worker() {
    let _one = ONE_AT_A_TIME.lock().await;
    let (text, sampling) = ask("g-final-only", json!({}), Some(busy_defaults())).await;
    assert!(text.starts_with("200 "), "{text}");
    assert_eq!(sampling.top_k, None);
    assert_eq!(sampling.min_p, None);
    assert_eq!(sampling.repetition_penalty, None);
    assert_eq!(sampling.frequency_penalty, None);
    assert_eq!(sampling.presence_penalty, None);
    assert_eq!(sampling.penalty_last_n, None);
}

/// A sampler set to its neutral value is not a request for the sampler: it is accepted.
#[tokio::test(flavor = "multi_thread")]
async fn neutral_values_of_samplers_gptoss_lacks_are_accepted() {
    let _one = ONE_AT_A_TIME.lock().await;
    let neutral =
        json!({"repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0});
    let (text, sampling) = ask("g-final-only", neutral, None).await;
    assert!(text.starts_with("200 "), "{text}");
    assert_eq!(sampling.repetition_penalty, None);
}

/// Qwen takes every sampler: the request's and the defaults' reach the worker.
#[tokio::test(flavor = "multi_thread")]
async fn qwen_keeps_every_sampler_of_the_request_and_the_defaults() {
    let _one = ONE_AT_A_TIME.lock().await;
    let (text, sampling) = ask("q-text", json!({}), Some(busy_defaults())).await;
    assert!(text.starts_with("200 "), "{text}");
    assert_eq!(sampling.top_k, Some(20));
    assert_eq!(sampling.min_p, Some(0.05));
    assert_eq!(sampling.repetition_penalty, Some(1.1));
    assert_eq!(sampling.frequency_penalty, Some(0.1));
    assert_eq!(sampling.presence_penalty, Some(0.2));
    assert_eq!(sampling.penalty_last_n, Some(64));
    let own = json!({
        "top_k": 5, "min_p": 0.2, "repetition_penalty": 1.3, "frequency_penalty": 0.4, "presence_penalty": 0.5
    });
    let (_, sampling) = ask("q-text", own, Some(busy_defaults())).await;
    assert_eq!(sampling.top_k, Some(5));
    assert_eq!(sampling.min_p, Some(0.2));
    assert_eq!(sampling.repetition_penalty, Some(1.3));
    assert_eq!(sampling.frequency_penalty, Some(0.4));
    assert_eq!(sampling.presence_penalty, Some(0.5));
}
