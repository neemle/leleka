//! The retained completed Native arm and the checks of the MTP window witnesses of a candidate arm.
use super::{Arm, FRAME_LIMIT, Value, WindowWitness, json, sealed_bytes, sha};

pub(super) const BASELINE_SHA: &str = "4d61ee949d37a738500c889f23f07310b6d75c7c8dfe5f50173eceafe1882fbe";
pub(super) struct Baseline {
    pub(super) input_ids: Vec<u32>,
    pub(super) output_ids: Vec<u32>,
    pub(super) text: String,
}
pub(super) fn token_ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("actual baseline token array missing")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("baseline token is not u32")).unwrap())
        .collect()
}
fn assert_baseline_header(v: &Value) {
    assert_eq!(v["phase"], json!("warm"));
    assert_eq!(v["execution_policy"], json!("native64-same-dual-cache-retained-mtp-kv"));
    assert_eq!(v["completed"], json!(true));
    assert_eq!(v["terminal_published"], json!(true));
    assert_eq!(v["stopped"], json!(false));
    assert_eq!(v["finish_reason"], json!("Length"));
    assert_eq!(v["retained_prefix_tokens"], json!(0));
    assert_eq!(v["usage"], json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0}));
}
/// Checks one window witness of the baseline and appends its active ids; returns (offered, accepted).
fn baseline_window(w: &Value, active: &mut Vec<u32>) -> (u64, u64) {
    let steps = w["draft_steps"].as_u64().unwrap();
    let count = usize::try_from(w["verified_count"].as_u64().unwrap()).unwrap();
    let ids = token_ids(&w["verified_ids"]);
    assert_eq!(ids.len(), 4);
    assert!((1..=4).contains(&steps) && (1..=4).contains(&count));
    assert!(u64::try_from(count).unwrap() <= steps);
    assert_eq!(w["authoritative_eos"], json!(false));
    let matched = w["accepted_non_eos_drafts"].as_u64().unwrap();
    assert_eq!(matched, u64::try_from(count - 1).unwrap());
    active.extend_from_slice(&ids[..count]);
    (steps, matched)
}
/// Validates the actual active window witnesses, excluding unused padding IDs.
fn assert_baseline_windows(windows: &Value, output_ids: &[u32]) {
    let mut active = Vec::new();
    let mut offered = 0u64;
    let mut accepted = 0u64;
    for w in windows.as_array().unwrap() {
        let (steps, matched) = baseline_window(w, &mut active);
        offered += steps;
        accepted += matched;
    }
    assert_eq!(active.len(), 31);
    assert_eq!(active, output_ids[..31]);
    assert_eq!(offered, 31);
    assert_eq!(accepted, 23);
}
pub(super) fn baseline() -> Baseline {
    // This is the retained completed Native arm, not the failed whole campaign.
    // Root separately retains its source/model/request transfer provenance.
    let bytes = sealed_bytes("LELEKA_STRA169_NATIVE_BASELINE", 65536, "sealed retained Native baseline required");
    assert_eq!(sha(&bytes), BASELINE_SHA);
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_baseline_header(&v);
    let input_ids = token_ids(&v["input_token_ids"]);
    let output_ids = token_ids(&v["output_token_ids"]);
    assert_eq!(input_ids.len(), 202);
    assert_eq!(output_ids.len(), 32);
    let text = v["text"].as_str().unwrap().to_owned();
    assert!(text.len() <= FRAME_LIMIT);
    assert_baseline_windows(&v["windows"], &output_ids);
    Baseline { input_ids, output_ids, text }
}
/// A window with no draft capacity is only the single anchor before the reserved final public token.
fn assert_zero_draft_anchor(w: &WindowWitness, index: usize, count: usize, active: usize, outputs: usize) {
    // generate_mtp_resume reserves one final public authoritative token
    // outside the windows. Only its preceding single anchor can have
    // no available draft capacity. Padding is never an output token.
    assert_eq!(index + 1, count);
    assert_eq!(w.verified_count, 1);
    assert_eq!(w.accepted_non_eos_drafts, 0);
    assert_eq!(active + 1, outputs - 1);
}
pub(super) fn checked_candidate_window_prefix(windows: &[WindowWitness], output_ids: &[u32]) -> (usize, usize) {
    assert!(!output_ids.is_empty());
    let mut active = Vec::new();
    let mut offered = 0usize;
    let mut accepted = 0usize;
    for (index, w) in windows.iter().enumerate() {
        assert!((1..=4).contains(&w.verified_count));
        assert!(!w.authoritative_eos);
        assert_eq!(w.accepted_non_eos_drafts, w.verified_count - 1);
        if w.draft_steps == 0 {
            assert_zero_draft_anchor(w, index, windows.len(), active.len(), output_ids.len());
        } else {
            assert!((1..=4).contains(&w.draft_steps));
            assert!(w.verified_count - 1 <= w.draft_steps);
        }
        active.extend_from_slice(&w.verified_ids[..w.verified_count]);
        offered += w.draft_steps;
        accepted += w.accepted_non_eos_drafts;
    }
    assert_eq!(active.len(), output_ids.len() - 1);
    assert_eq!(active, output_ids[..active.len()]);
    (offered, accepted)
}
pub(super) fn candidate_windows(candidate: &Arm) -> (usize, usize) {
    let counts =
        checked_candidate_window_prefix(&candidate.measurement.windows, &candidate.measurement.output_token_ids);
    assert_eq!(counts.0, candidate.offered());
    counts
}
