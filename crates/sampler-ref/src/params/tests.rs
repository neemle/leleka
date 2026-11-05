//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn python_repr_matches_known_values() {
    for (x, want) in [
        (0.0, "0.0"),
        (1.0, "1.0"),
        (0.7, "0.7"),
        (0.95, "0.95"),
        (100.0, "100.0"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1.5e16, "1.5e+16"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (1.5e-7, "1.5e-07"),
        (123.456, "123.456"),
        (-2.5, "-2.5"),
        (0.1 + 0.2, "0.30000000000000004"),
    ] {
        assert_eq!(py_float_repr(x), want, "{x:?}");
    }
}

#[test]
fn absent_fields_are_the_originals_gen_defaults() {
    let p = SamplingParams::resolve(&RequestSampling::default()).unwrap();
    assert!(p.is_greedy());
    assert_eq!((p.top_p, p.top_k, p.min_p), (1.0, 20, 0.0));
    assert_eq!(
        (p.penalty_repeat, p.penalty_freq, p.penalty_present),
        (1.0, 0.0, 0.0)
    );
    assert_eq!(p.penalty_last_n, 0);
    assert_eq!(p.seed, None);
    assert_eq!(RequestSampling::default().gen_keys().unwrap(), "");
}

#[test]
fn top_k_normalises_to_the_engine_range() {
    for (given, want) in [(0, 64), (1, 1), (20, 20), (64, 64), (65, 64), (100_000, 64)] {
        let r = RequestSampling {
            top_k: Some(given),
            ..Default::default()
        };
        assert_eq!(SamplingParams::resolve(&r).unwrap().top_k, want);
        assert_eq!(r.gen_keys().unwrap(), format!(" top_k={want}"));
    }
}

#[test]
fn a_penalty_without_a_window_gets_64() {
    let r = RequestSampling {
        presence_penalty: Some(0.5),
        ..Default::default()
    };
    let p = SamplingParams::resolve(&r).unwrap();
    assert_eq!(p.penalty_last_n, 64);
    assert_eq!(
        r.gen_keys().unwrap(),
        " penalty_present=0.5 penalty_last_n=64"
    );
    // a window with no active penalty is not emitted and not applied
    let r = RequestSampling {
        penalty_last_n: Some(10),
        ..Default::default()
    };
    assert_eq!(SamplingParams::resolve(&r).unwrap().penalty_last_n, 0);
    assert_eq!(r.gen_keys().unwrap(), "");
    // an explicit window wins; a zero window falls back to 64 like Python
    let r = RequestSampling {
        repetition_penalty: Some(1.1),
        penalty_last_n: Some(0),
        ..Default::default()
    };
    assert_eq!(SamplingParams::resolve(&r).unwrap().penalty_last_n, 64);
    let r = RequestSampling {
        repetition_penalty: Some(1.1),
        penalty_last_n: Some(4097),
        ..Default::default()
    };
    let p = SamplingParams::resolve(&r).unwrap();
    assert_eq!(p.penalty_last_n, 4097);
    assert_eq!(p.history_slots(), 4096);
}

#[test]
fn engine_params_follow_generate_cpp() {
    let r = RequestSampling {
        temperature: Some(0.7),
        top_p: Some(0.9),
        seed: Some(42),
        ..Default::default()
    };
    let sp = SamplingParams::resolve(&r).unwrap().to_sampler_params(999);
    assert!(!sp.greedy);
    assert_eq!(sp.seed, 42);
    assert_eq!(sp.counter, 0);
    assert_eq!(sp.min_keep, 1);
    assert_eq!(sp.temperature, 0.7f32);
    // no seed: the caller's entropy
    let r = RequestSampling {
        temperature: Some(1.0),
        ..Default::default()
    };
    assert_eq!(
        SamplingParams::resolve(&r)
            .unwrap()
            .to_sampler_params(999)
            .seed,
        999
    );
    // temperature 0 stays greedy whatever else is set
    let r = RequestSampling {
        temperature: Some(0.0),
        top_p: Some(0.5),
        ..Default::default()
    };
    assert!(
        SamplingParams::resolve(&r)
            .unwrap()
            .to_sampler_params(1)
            .greedy
    );
}

#[test]
fn invalid_fields_are_rejected() {
    let bad = |r: RequestSampling| SamplingParams::resolve(&r).unwrap_err().field;
    let d = RequestSampling::default;
    assert_eq!(
        bad(RequestSampling {
            temperature: Some(-0.1),
            ..d()
        }),
        "temperature"
    );
    assert_eq!(
        bad(RequestSampling {
            temperature: Some(2.5),
            ..d()
        }),
        "temperature"
    );
    assert_eq!(
        bad(RequestSampling {
            temperature: Some(f64::NAN),
            ..d()
        }),
        "temperature"
    );
    assert_eq!(
        bad(RequestSampling {
            top_p: Some(1.5),
            ..d()
        }),
        "top_p"
    );
    assert_eq!(
        bad(RequestSampling {
            top_p: Some(f64::INFINITY),
            ..d()
        }),
        "top_p"
    );
    assert_eq!(
        bad(RequestSampling {
            top_k: Some(-1),
            ..d()
        }),
        "top_k"
    );
    assert_eq!(
        bad(RequestSampling {
            min_p: Some(1.01),
            ..d()
        }),
        "min_p"
    );
    assert_eq!(
        bad(RequestSampling {
            repetition_penalty: Some(0.0),
            ..d()
        }),
        "repetition_penalty"
    );
    assert_eq!(
        bad(RequestSampling {
            frequency_penalty: Some(3.0),
            ..d()
        }),
        "frequency_penalty"
    );
    assert_eq!(
        bad(RequestSampling {
            presence_penalty: Some(f64::NAN),
            ..d()
        }),
        "presence_penalty"
    );
    assert_eq!(
        bad(RequestSampling {
            penalty_last_n: Some(-1),
            ..d()
        }),
        "penalty_last_n"
    );
    // a bad request never reaches the wire either
    assert!(
        RequestSampling {
            top_k: Some(-5),
            ..d()
        }
        .gen_keys()
        .is_err()
    );
}

#[test]
fn config_defaults_use_the_servers_stricter_ranges() {
    let d = RequestSampling::default;
    assert!(
        RequestSampling {
            top_p: Some(0.0),
            ..d()
        }
        .validate()
        .is_ok()
    );
    assert!(
        RequestSampling {
            top_p: Some(0.0),
            ..d()
        }
        .validate_config_defaults()
        .is_err()
    );
    assert!(
        RequestSampling {
            top_k: Some(0),
            ..d()
        }
        .validate_config_defaults()
        .is_err()
    );
    assert!(
        RequestSampling {
            top_k: Some(65),
            ..d()
        }
        .validate_config_defaults()
        .is_err()
    );
    assert!(
        RequestSampling {
            presence_penalty: Some(-0.5),
            ..d()
        }
        .validate_config_defaults()
        .is_err()
    );
    assert!(
        RequestSampling {
            seed: Some(0),
            ..d()
        }
        .validate_config_defaults()
        .is_err()
    );
    assert!(
        RequestSampling {
            temperature: Some(0.6),
            top_k: Some(20),
            seed: Some(7),
            ..d()
        }
        .validate_config_defaults()
        .is_ok()
    );
}

#[test]
fn overlay_lets_the_request_win_including_explicit_zero() {
    let defaults = RequestSampling {
        temperature: Some(0.6),
        top_p: Some(0.95),
        top_k: Some(20),
        ..Default::default()
    };
    let request = RequestSampling {
        temperature: Some(0.0),
        seed: Some(9),
        ..Default::default()
    };
    let merged = RequestSampling::overlay(&defaults, &request);
    assert_eq!(merged.temperature, Some(0.0));
    assert_eq!(merged.top_p, Some(0.95));
    assert_eq!(merged.seed, Some(9));
    assert!(SamplingParams::resolve(&merged).unwrap().is_greedy());
}

#[test]
fn fixed_point_requests_match_the_decimal_the_client_wrote() {
    let f = FixedPoint {
        temperature_milli: 700,
        top_p_micro: Some(950_000),
        top_k: Some(40),
        min_p_micro: Some(50_000),
        repetition_penalty_micro: Some(1_100_000),
        frequency_penalty_micro: Some(-250_000),
        presence_penalty_micro: Some(500_000),
        penalty_last_n: Some(128),
        seed: Some(9),
    };
    let r = RequestSampling::from_fixed_point(&f);
    assert_eq!(r.temperature, Some(0.7));
    assert_eq!(r.top_p, Some(0.95));
    assert_eq!(r.min_p, Some(0.05));
    assert_eq!(r.repetition_penalty, Some(1.1));
    assert_eq!(r.frequency_penalty, Some(-0.25));
    let p = SamplingParams::resolve(&r).unwrap();
    assert!(p.needs_sampler() && !p.is_greedy());
    assert_eq!((p.top_k, p.penalty_last_n), (40, 128));
    // the all-default request stays on the plain greedy path
    let d = SamplingParams::resolve(&RequestSampling::from_fixed_point(&FixedPoint::default()))
        .unwrap();
    assert!(d.is_greedy() && !d.needs_sampler());
    // greedy with a penalty still needs the penalised argmax
    let g = FixedPoint {
        presence_penalty_micro: Some(500_000),
        ..FixedPoint::default()
    };
    let g = SamplingParams::resolve(&RequestSampling::from_fixed_point(&g)).unwrap();
    assert!(g.is_greedy() && g.needs_sampler());
    // out-of-range temperatures are refused
    let hot = FixedPoint {
        temperature_milli: 2001,
        ..FixedPoint::default()
    };
    assert!(SamplingParams::resolve(&RequestSampling::from_fixed_point(&hot)).is_err());
}

#[test]
fn wire_floats_go_through_the_decimal_text() {
    assert_eq!(wire_f32(0.7), 0.7f32);
    assert_eq!(wire_f32(1e-7), 1e-7f32);
    assert_eq!(wire_f32(1.0), 1.0f32);
}
