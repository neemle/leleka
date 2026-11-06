//! Golden captures of what the gateway answers for a scripted model output, for both families (STRA-338 S23).
//!
//! A scripted worker answers the real `create` handler with a fixed token sequence, once as a stream and once as a
//! buffered answer. The bytes the client would read (status, content type, SSE frames or the JSON body) are stored
//! after the volatile parts (ids made of the clock and a counter, timestamps) are replaced. The scripts are in
//! `tests/fixtures/golden/output_cases.json`, the expected captures in `output_events.json`. The captures were recorded
//! on the code before the output decoding moved behind `OutputEvent`; a difference is a bug of the new code, never a
//! reason to record again. All scripts are synthetic: no capture of a real session is committed.
//!
//! This is its own test binary: the cases switch the process-wide tool-call recovery, so nothing else may run beside
//! them, and the tests of this file take a lock.

mod capture;
mod live;
mod sampling;
mod script;
mod vocab;

use std::{fs, path::PathBuf};

use serde_json::Value;
use tokio::sync::Mutex;

use capture::{normalize, run_case};
use script::{Case, load_cases};
use vocab::Codecs;

/// One test at a time: the recovery switch is process-wide.
static ONE_AT_A_TIME: Mutex<()> = Mutex::const_new(());

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/golden")
        .join(name)
}

fn cases() -> Vec<Case> {
    load_cases(&fs::read_to_string(fixture("output_cases.json")).unwrap())
}

/// Every case in both modes, as `<name>/stream` and `<name>/buffered`.
async fn capture_all(codecs: &Codecs) -> Vec<(String, String)> {
    let mut captures = Vec::new();
    for case in cases() {
        for (mode, stream) in [("stream", true), ("buffered", false)] {
            let capture = run_case(&case, stream, codecs).await;
            captures.push((format!("{}/{mode}", case.name), capture));
        }
    }
    captures
}

#[tokio::test(flavor = "multi_thread")]
async fn gateway_answers_for_scripted_output_match_the_recorded_golden() {
    let _one = ONE_AT_A_TIME.lock().await;
    let golden: Value =
        serde_json::from_str(&fs::read_to_string(fixture("output_events.json")).unwrap()).unwrap();
    let captures = capture_all(&Codecs::new()).await;
    assert_eq!(
        captures.len(),
        golden.as_object().unwrap().len(),
        "case count"
    );
    for (name, actual) in captures {
        assert_eq!(golden[&name].as_str(), Some(actual.as_str()), "{name}");
    }
}

/// The commit the expected captures were recorded on: the code before the output decoding moved behind `OutputEvent`.
const RECORDED_ON: &str = "08afbf216";

/// Recording is refused on code that has the output module: a changed code must never pass by recording its own
/// captures. Set `OUTPUT_GOLDEN_RECORD` to the commit of the pre-S23 tree the test runs in.
fn assert_recording_is_allowed() {
    let commit = std::env::var("OUTPUT_GOLDEN_RECORD")
        .expect("set OUTPUT_GOLDEN_RECORD to the commit recorded on");
    assert!(
        commit.starts_with(RECORDED_ON),
        "the golden is recorded on {RECORDED_ON}, not {commit}"
    );
    let output =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../crates/gateway-domain/src/output.rs");
    assert!(
        !output.exists(),
        "this tree has the output module: record on {RECORDED_ON}, not on it"
    );
}

/// Rewrites the expected captures. Only for recording on the code before the change, never to make changed code pass.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "records tests/fixtures/golden/output_events.json on the code before S23 (OUTPUT_GOLDEN_RECORD)"]
async fn regenerate_output_golden() {
    assert_recording_is_allowed();
    let _one = ONE_AT_A_TIME.lock().await;
    let mut golden = serde_json::Map::new();
    for (name, text) in capture_all(&Codecs::new()).await {
        golden.insert(name, Value::String(text));
    }
    let text = serde_json::to_string_pretty(&Value::Object(golden)).unwrap() + "\n";
    fs::write(fixture("output_events.json"), text).unwrap();
    fs::write(
        fixture("output_events.recorded_on"),
        format!("{RECORDED_ON}\n"),
    )
    .unwrap();
}

#[test]
fn the_captures_name_the_commit_they_were_recorded_on() {
    let recorded = fs::read_to_string(fixture("output_events.recorded_on")).unwrap();
    assert_eq!(recorded.trim(), RECORDED_ON);
}

/// The captures do not depend on the run: two runs agree.
#[tokio::test(flavor = "multi_thread")]
async fn output_captures_are_deterministic() {
    let _one = ONE_AT_A_TIME.lock().await;
    let codecs = Codecs::new();
    assert_eq!(capture_all(&codecs).await, capture_all(&codecs).await);
}

/// The call ids of a buffered capture, in output order.
fn call_ids(capture: &str) -> Vec<String> {
    let body: Value = serde_json::from_str(capture.split_once('\n').unwrap().1).unwrap();
    let items = body["output"].as_array().unwrap();
    items
        .iter()
        .filter_map(|item| item["call_id"].as_str().map(str::to_owned))
        .collect()
}

/// Codex pairs a tool output with its call by `call_id`: two calls of one response must not share one.
#[tokio::test(flavor = "multi_thread")]
async fn two_calls_of_one_response_have_different_call_ids() {
    let _one = ONE_AT_A_TIME.lock().await;
    let codecs = Codecs::new();
    for name in [
        "q-tools-two-calls",
        "g-preamble-and-two-calls",
        "q-think-two-calls",
    ] {
        let case = cases().into_iter().find(|case| case.name == name).unwrap();
        let ids = call_ids(&run_case(&case, false, &codecs).await);
        assert_eq!(ids.len(), 2, "{name}: {ids:?}");
        assert_ne!(ids[0], ids[1], "{name}");
    }
}

/// The reasoning tokens of a response end at the token that completed the `</think>` marker.
#[tokio::test(flavor = "multi_thread")]
async fn reasoning_tokens_end_at_the_token_that_completes_the_marker() {
    let _one = ONE_AT_A_TIME.lock().await;
    let codecs = Codecs::new();
    for case in cases()
        .into_iter()
        .filter(|case| case.reasoning_tokens.is_some())
    {
        let body: Value = serde_json::from_str(
            run_case(&case, false, &codecs)
                .await
                .split_once('\n')
                .unwrap()
                .1,
        )
        .unwrap();
        let counted = body["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64();
        assert_eq!(counted, case.reasoning_tokens, "{}", case.name);
    }
}

#[test]
fn ids_are_numbered_by_first_appearance_and_keep_their_suffix() {
    let text =
        r#"["resp_1a_2","call_1a_2_0","call_1a_2_1","call_1a_2_0","msg_1a_2_0","created_at":17]"#;
    let expected =
        r#"["resp_ID0","call_ID1_0","call_ID2_1","call_ID1_0","msg_ID3_0","created_at":0]"#;
    assert_eq!(normalize(text), expected);
}
