//! Pins the host's request setup: a greedy request without penalties keeps the plain argmax head, invalid sampler
//! parameters are refused before any window, and the host outcome carries the four things the stack decides on.

use super::{HostOutcome, RequestSampling, SamplerParams, SamplerPath};

fn greedy() -> SamplerParams {
    crate::qwen_forward::original_serve_config::greedy_params(1)
}

#[test]
fn a_greedy_request_without_penalties_does_not_enable_the_sampling_head() {
    let sampling = RequestSampling::new(greedy(), SamplerPath::Split).unwrap();
    assert!(!sampling.enabled());
    let mut penalized = greedy();
    penalized.penalty_last_n = 64;
    assert!(RequestSampling::new(penalized, SamplerPath::Split).unwrap().enabled());
    let mut stochastic = SamplerParams::default();
    stochastic.temperature = 0.7;
    stochastic.greedy = false;
    assert!(RequestSampling::new(stochastic, SamplerPath::OneBlock).unwrap().enabled());
}

#[test]
fn invalid_sampler_parameters_are_refused_before_any_window() {
    let mut bad = greedy();
    bad.top_p = 1.5;
    assert!(RequestSampling::new(bad, SamplerPath::Split).is_err());
    let mut nan = greedy();
    nan.temperature = f32::NAN;
    assert!(RequestSampling::new(nan, SamplerPath::Split).is_err());
}

#[test]
fn the_host_outcome_names_the_four_things_the_stack_decides_on() {
    let outcome = HostOutcome { failed: false, dirty: true, state_lag: true, position: 9 };
    assert!(outcome.dirty && outcome.state_lag && !outcome.failed);
    assert_eq!(outcome.position, 9);
}
