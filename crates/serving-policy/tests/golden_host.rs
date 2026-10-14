//! Stride selection and the stall watchdog against the Original's C++ host build
//! (fixture from `oracle/build_oracle.sh`: `logits_selection.hpp` unmodified, the watchdog loop driven
//! by an injected clock).

use leleka_serving_policy::stride::{parse_stride, row_count, selected};
use leleka_serving_policy::watchdog::{Counters, StallWatchdog, Verdict};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/host_oracle.json")).unwrap()
}

#[test]
fn stride_parsing_equals_the_header() {
    for case in fixture()["parse"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let got = parse_stride(text);
        if case["ok"].as_bool().unwrap() {
            assert_eq!(got, case["value"].as_i64(), "{text:?}");
        } else {
            assert_eq!(got, None, "{text:?}");
        }
    }
}

#[test]
fn stride_selection_and_row_counts_equal_the_header() {
    let fixture = fixture();
    let cases = fixture["selected"].as_array().unwrap();
    assert_eq!(cases.len(), 100);
    for case in cases {
        let total = case["total"].as_i64().unwrap();
        let stride = case["stride"].as_i64().unwrap();
        assert_eq!(row_count(total, stride), case["rows"].as_i64().unwrap());
        let want: Vec<i64> = case["kept"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let got: Vec<i64> = (-2..total + 2)
            .filter(|p| selected(*p, total, stride))
            .collect();
        assert_eq!(got, want, "total {total} stride {stride}");
    }
}

#[test]
fn watchdog_scenarios_equal_the_engine_loop() {
    let fixture = fixture();
    let mut fired = 0;
    for scenario in fixture["watchdog"].as_array().unwrap() {
        let limit = scenario["limit_s"].as_i64().unwrap();
        let mut dog = StallWatchdog::new(limit, 0, Counters::default());
        for step in scenario["steps"].as_array().unwrap() {
            let counters = Counters {
                beats: step["beats"].as_u64().unwrap(),
                busy: step["busy"].as_bool().unwrap(),
                ticks: step["ticks"].as_u64().unwrap(),
            };
            let verdict = dog.poll(step["at_ms"].as_u64().unwrap(), counters);
            let want = step["layers_since"].as_i64().unwrap();
            match verdict {
                Verdict::Healthy => assert_eq!(want, -1, "limit {limit} step {step}"),
                Verdict::Stalled { layers_since, .. } => {
                    assert_eq!(layers_since as i64, want, "limit {limit} step {step}");
                    fired += 1;
                }
            }
        }
    }
    assert!(fired >= 6, "{fired}");
}
