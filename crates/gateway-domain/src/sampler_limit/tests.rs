//! Unit tests of the sampler limit.

use super::*;

const LIMIT: SamplingLimit = SamplingLimit {
    unsupported: &[
        Sampler::TopK,
        Sampler::RepetitionPenalty,
        Sampler::PresencePenalty,
    ],
    message: "limited",
};

#[test]
fn the_first_unsupported_sampler_that_is_set_is_named() {
    let neutral = RequestSampling {
        repetition_penalty: Some(1.0),
        presence_penalty: Some(0.0),
        min_p: Some(0.1),
        ..Default::default()
    };
    assert_eq!(unsupported_sampler(&neutral, &LIMIT), None);
    let set = RequestSampling {
        presence_penalty: Some(0.5),
        repetition_penalty: Some(1.1),
        ..neutral
    };
    assert_eq!(
        unsupported_sampler(&set, &LIMIT),
        Some("repetition_penalty")
    );
}

#[test]
fn the_unsupported_samplers_leave_the_request() {
    let mut request: CreateRequest = serde_json::from_value(
        serde_json::json!({"model": "m", "input": "x", "top_k": 5, "min_p": 0.1, "repetition_penalty": 1.2,
            "penalty_last_n": 64, "frequency_penalty": 0.3}),
    )
    .unwrap();
    drop_unsupported_samplers(&mut request, &LIMIT);
    assert_eq!(request.top_k, None);
    assert_eq!(request.repetition_penalty, None);
    assert_eq!(request.penalty_last_n, None);
    assert_eq!(request.min_p, Some(0.1));
    assert_eq!(request.frequency_penalty, Some(0.3));
}
