//! Tests of shared defaults: unknown and empty keys, normalisation like the Original, config range checks, the
//! precedence request over shared over config, llama-server names in props, aliases, and Python repr of values.

use super::*;
use serde_json::json;

#[test]
fn unknown_keys_are_refused_unless_their_value_is_empty() {
    let d = clean_shared_defaults(&json!({"top_p": null, "x": null, "min_p": ""})).unwrap();
    assert!(d.is_empty());
    assert_eq!(
        clean_shared_defaults(&json!({"min_p": 0.1})),
        Err("unknown setting 'min_p'".to_owned())
    );
}

#[test]
fn empty_and_null_values_are_dropped() {
    let d = clean_shared_defaults(&json!({"temperature": "", "top_p": null})).unwrap();
    assert!(d.is_empty());
    assert!(clean_shared_defaults(&Value::Null).unwrap().is_empty());
    assert!(clean_shared_defaults(&json!([1])).is_err());
}

#[test]
fn valid_values_are_normalised_like_the_original() {
    let d = clean_shared_defaults(&json!({"temperature": 1, "top_k": 40.0, "seed": 7,
        "reasoning_effort": "high", "max_tokens": 100, "top_p": 1}))
    .unwrap();
    assert_eq!(d.temperature, Some(1.0));
    assert_eq!(d.top_k, Some(40));
    assert_eq!(d.seed, Some(7));
    assert_eq!(d.max_tokens, Some(100));
    assert_eq!(d.top_p, Some(1.0));
    assert_eq!(
        d.to_json(),
        json!({"reasoning_effort": "high", "temperature": 1.0, "top_p": 1.0, "top_k": 40,
            "seed": 7, "max_tokens": 100})
    );
}

#[test]
fn config_block_checks_the_originals_ranges() {
    let c = sampling_defaults_from_config(&json!({"temperature": 0.7, "top_p": 0.9,
        "top_k": 40, "min_p": 0.05, "presence_penalty": 0.5, "repetition_penalty": 1.1,
        "frequency_penalty": 0.0, "penalty_last_n": 128, "seed": 5,
        "experimental_speed_projection": true, "nonsense": 1}))
    .unwrap();
    assert_eq!(c.sampling.top_k, Some(40));
    assert_eq!(c.ignored, vec!["nonsense".to_owned()]);
    assert_eq!(c.experimental_speed_projection, Some(true));
    for (key, bad) in [
        ("temperature", json!(-1)),
        ("top_p", json!(0)),
        ("min_p", json!(1.5)),
        ("top_k", json!(0)),
        ("top_k", json!(65)),
        ("top_k", json!(1.5)),
        ("presence_penalty", json!(-0.1)),
        ("repetition_penalty", json!(0)),
        ("penalty_last_n", json!(-1)),
        ("seed", json!(0)),
        ("seed", json!(true)),
        ("experimental_speed_projection", json!(1)),
    ] {
        assert!(
            sampling_defaults_from_config(&json!({ key: bad.clone() })).is_err(),
            "{key}={bad}"
        );
    }
}

#[test]
fn shared_wins_over_config_and_the_request_wins_over_both() {
    let config = sampling_defaults_from_config(&json!({"temperature": 0.3, "min_p": 0.1})).unwrap();
    let shared = clean_shared_defaults(&json!({"temperature": 0.9, "seed": 4})).unwrap();
    let merged = merged_defaults(&config, &shared);
    assert_eq!(merged.sampling.temperature, Some(0.9));
    assert_eq!(merged.sampling.min_p, Some(0.1));
    assert_eq!(merged.sampling.seed, Some(4));
    let request = RequestSampling {
        temperature: Some(0.0),
        ..Default::default()
    };
    let effective = RequestSampling::overlay(&merged.sampling, &request);
    assert_eq!(effective.temperature, Some(0.0), "explicit 0 stays greedy");
    assert_eq!(effective.min_p, Some(0.1));
}

#[test]
fn props_params_use_llama_server_names() {
    let config =
        sampling_defaults_from_config(&json!({"repetition_penalty": 1.1, "penalty_last_n": 64}))
            .unwrap();
    let shared = clean_shared_defaults(&json!({"max_tokens": 512})).unwrap();
    let params = merged_defaults(&config, &shared).props_params(&shared);
    assert_eq!(
        params,
        json!({"repeat_penalty": 1.1, "repeat_last_n": 64, "n_predict": 512})
    );
}

#[test]
fn aliases_are_trimmed_deduplicated_and_never_the_model() {
    assert_eq!(
        normalize_aliases(&json!([" gpt ", "gpt", "", "m", "claude"]), "m"),
        Ok(vec!["gpt".to_owned(), "claude".to_owned()])
    );
    assert_eq!(
        normalize_aliases(&json!("a, b ,a,,m"), "m"),
        Ok(vec!["a".to_owned(), "b".to_owned()])
    );
    assert_eq!(normalize_aliases(&Value::Null, "m"), Ok(vec![]));
    assert_eq!(
        normalize_aliases(&json!([1]), "m").unwrap_err(),
        "aliases=[1]: expected a list of model names"
    );
    assert!(normalize_aliases(&json!({"a": 1}), "m").is_err());
}

#[test]
fn python_repr_of_values() {
    assert_eq!(py_repr(&json!(true)), "True");
    assert_eq!(py_repr(&json!(null)), "None");
    assert_eq!(py_repr(&json!("it's")), "\"it's\"");
    assert_eq!(py_repr(&json!(1.5)), "1.5");
    assert_eq!(py_repr(&json!([1, "a"])), "[1, 'a']");
    assert_eq!(py_repr(&json!({"a": 1})), "{'a': 1}");
}

#[test]
fn shared_max_tokens_only_fills_a_missing_limit() {
    let shared = clean_shared_defaults(&json!({"max_tokens": 77})).unwrap();
    assert_eq!(shared_max_tokens(None, &shared), Some(77));
    assert_eq!(shared_max_tokens(Some(0), &shared), Some(77));
    assert_eq!(shared_max_tokens(Some(5), &shared), Some(5));
    assert_eq!(shared_max_tokens(None, &SharedDefaults::default()), None);
}
