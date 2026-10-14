//! `request_timings` and `Service.set_aliases` against the Original's real Python
//! (fixture from `control-plane/tests/golden/gen_goldens.py timings`).

use leleka_serving_policy::shared::normalize_aliases;
use leleka_serving_policy::timings::{Last, request_timings};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/timings.json")).unwrap()
}

#[test]
fn timings_equal_python() {
    let fixture = fixture();
    let cases = fixture["timings"].as_array().unwrap();
    assert!(cases.len() > 30);
    for case in cases {
        let last = &case["last"];
        let prompt_tokens = case["prompt_tokens"].as_u64().unwrap();
        let generated = case["generated"].as_u64().unwrap();
        if last.as_object().is_some_and(|o| o.is_empty()) {
            continue; // MockEngine keeps no clock: Python answers None and the caller shows null
        }
        let got = request_timings(
            &Last {
                prompt_tokens,
                generated: last["generated"].as_u64().unwrap_or(0),
                prompt_ms: last["prompt_ms"].as_f64().unwrap(),
                decode_ms: last["decode_ms"].as_f64().unwrap_or(0.0),
                reused: last["reused"].as_u64(),
                drafts_offered: last["drafts_offered"].as_u64(),
                drafts_accepted: last["drafts_accepted"].as_u64(),
            },
            generated,
        );
        assert_eq!(got, case["timings"], "{case}");
    }
}

#[test]
fn aliases_equal_python() {
    for case in fixture()["aliases"].as_array().unwrap() {
        let got = normalize_aliases(&case["input"], "m");
        match (case.get("ok"), case.get("error")) {
            (Some(ok), None) => assert_eq!(serde_json::json!(got.unwrap()), *ok, "{case}"),
            (None, Some(error)) => assert_eq!(got.unwrap_err(), error.as_str().unwrap(), "{case}"),
            _ => unreachable!(),
        }
    }
}
