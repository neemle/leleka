//! Private five fresh public requests on the caller's one admitted model owner.
//! This helper neither loads weights nor supplies an output oracle.
use super::{
    Arm, CAP, EvaluationExecution, FinishReason, GenerationRequest, Inputs, KAR_MTP_PROFILE, MODEL_DIGEST, OpenOptions,
    OpenOptionsExt, Read, Tokenizer, Value, candidate_windows, env, json, path, prepare_prompt, save, sha, token_ids,
};
use std::os::unix::fs::MetadataExt;
const CASE_COUNT: usize = 5;
const BASE_FRAME_SHA: &str = "9512d4883fca31282206c3a03c8d4d3f3085b5c1dfedd998c8957061e01514e4";
const PHASES: [&str; CASE_COUNT] = ["case-1", "case-2", "case-3", "case-4", "case-5"];
const POLICY: &str = "integer-gu-gr256-queued-input-compact-head-digest-capture-spill-floor-1GiB";

fn fields(value: &Value, expected: &[&str]) {
    let object = value.as_object().expect("closed public object required");
    assert_eq!(object.len(), expected.len());
    assert!(object.keys().all(|key| expected.contains(&key.as_str())));
}
fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key].as_str().expect("sealed public string missing")
}
fn number(value: &Value, key: &str) -> u64 {
    value[key].as_u64().expect("sealed public integer missing")
}
fn pinned_json(file: &std::path::Path, digest: &str, uid: u32) -> Value {
    assert!(file.is_absolute());
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let mut f =
        OpenOptions::new().read(true).custom_flags(0x20000 | 0x800).open(file).expect("sealed public file unavailable");
    let metadata = f.metadata().unwrap();
    assert!(metadata.is_file() && metadata.uid() == uid);
    assert!(metadata.len() <= 65536);
    let mut bytes = Vec::new();
    Read::by_ref(&mut f).take(65537).read_to_end(&mut bytes).unwrap();
    assert!(bytes.len() <= 65536);
    assert_eq!(sha(&bytes), digest);
    serde_json::from_slice(&bytes).expect("sealed public JSON invalid")
}
struct Case {
    request: GenerationRequest,
    ids: Vec<u32>,
    admission: Value,
}
pub(super) struct FiveCaseReport {
    arms: Vec<Arm>,
    admission: Value,
    boundary_error: Option<&'static str>,
    policy: &'static str,
}
impl FiveCaseReport {
    /// Caller must first close every session/cache/output/Context and preserve
    /// any primary generation failure, exactly as the original loaded fixture.
    pub(super) fn assert_after_teardown(&self) {
        assert!(self.boundary_error.is_none(), "five-case completed boundary refused");
        assert_eq!(self.arms.len(), CASE_COUNT);
        let mut offered = 0;
        let mut accepted = 0;
        for arm in &self.arms {
            assert!(completed_boundary(arm));
            let counts = candidate_windows(arm);
            offered += counts.0;
            accepted += counts.1;
        }
        assert!(offered > 0 && accepted > 0, "actual five-case MTP was not exercised");
    }
    pub(super) fn json_after_teardown(&self) -> Value {
        let cases: Vec<_> = self.arms.iter().enumerate().map(|(i, arm)| arm.json(PHASES[i], self.policy)).collect();
        json!({"schema":1,"admission":self.admission,"cases":cases,
            "boundary_error":self.boundary_error,"one_loaded_owner":true,
            "fresh_target_draft_each_case":true,"retained_prefix_tokens":0,
            "cache_state":"same retained expert/KAR/dense owners; actual per-case before/after counters recorded; \
                no cold/warm equivalence assumption",
            "scope":"owner generation through Usage/terminal, true channel EOF and consumer join; \
                no HTTP/end-agent claim",
            "quality_against_original17":null,"paired_performance_accepted":false,
            "requires_root_matching_genuine_original17_cases":true})
    }
}
fn completed_boundary(arm: &Arm) -> bool {
    arm.measurement.completed
        && arm.measurement.terminal_published
        && !arm.measurement.stopped
        && matches!(arm.reason, FinishReason::Length)
        && arm.measurement.retained_prefix_tokens == 0
        && arm.usage.reused_input_tokens == 0
        && arm.usage.input_tokens == u64::try_from(arm.measurement.input_token_ids.len()).unwrap()
        && arm.usage.output_tokens == u64::from(CAP)
        && arm.measurement.output_token_ids.len() == CAP as usize
}
/// The closed manifest header, bound to this build's renderer; returns the renderer digest.
fn admit_manifest_header(manifest: &Value) -> String {
    fields(
        manifest,
        &["schema", "case_count", "baseline_frame_sha256", "model_digest", "renderer_source_sha256", "cases"],
    );
    assert_eq!(number(manifest, "schema"), 1);
    assert_eq!(number(manifest, "case_count"), CASE_COUNT as u64);
    assert_eq!(text(manifest, "baseline_frame_sha256"), BASE_FRAME_SHA);
    assert_eq!(text(manifest, "model_digest"), MODEL_DIGEST);
    let renderer = sha(include_bytes!("../../../../gateway-text/src/prompt.rs"));
    assert_eq!(text(manifest, "renderer_source_sha256"), renderer);
    renderer
}
/// The sealed frame matches its manifest entry and this build's renderer and model.
fn check_frame(frame: &Value, entry: &Value, renderer: &str) {
    fields(
        frame,
        &[
            "renderer_source_sha256",
            "framed_prompt",
            "framed_prompt_sha256",
            "input_token_ids",
            "framed_count",
            "model_digest",
            "max_output_tokens",
            "temperature_milli",
        ],
    );
    assert_eq!(text(frame, "renderer_source_sha256"), renderer);
    assert_eq!(text(frame, "model_digest"), MODEL_DIGEST);
    assert_eq!(number(frame, "max_output_tokens"), u64::from(CAP));
    assert_eq!(number(frame, "temperature_milli"), 0);
    let count = number(frame, "framed_count");
    assert!((1..2048).contains(&count));
    assert_eq!(count, number(entry, "framed_count"));
    let prompt = text(frame, "framed_prompt");
    assert!(!prompt.is_empty() && !prompt.contains('\0'));
    assert_eq!(sha(prompt.as_bytes()), text(frame, "framed_prompt_sha256"));
}
/// The IDs of the frame hash to the entry's digests and fit the wire line.
fn check_ids(ids: &[u32], entry: &Value) {
    assert!(ids.iter().all(|id| *id < 248320));
    let mut raw = Vec::new();
    for id in ids {
        raw.extend_from_slice(&id.to_le_bytes());
    }
    assert_eq!(sha(&raw), text(entry, "input_ids_sha256"));
    let wire = format!("GEN 32 {}\n", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    assert!(wire.len() <= 32768);
    assert_eq!(wire.len() as u64, number(entry, "wire_bytes"));
    assert_eq!(sha(wire.as_bytes()), text(entry, "wire_sha256"));
}
const ENTRY_FIELDS: [&str; 8] = [
    "ordinal",
    "case_id",
    "frame_file",
    "frame_sha256",
    "framed_count",
    "input_ids_sha256",
    "wire_sha256",
    "wire_bytes",
];
/// One manifest entry admitted against its sealed frame and the actual tokenizer; `earlier` are the admitted cases.
fn admit_case(
    (i, entry): (usize, &Value),
    (tokenizer, renderer, uid): (&Tokenizer, &str, u32),
    earlier: &[Case],
) -> Case {
    fields(entry, &ENTRY_FIELDS);
    assert_eq!(number(entry, "ordinal"), i as u64);
    assert_eq!(text(entry, "case_id"), PHASES[i]);
    let frame = pinned_json(std::path::Path::new(text(entry, "frame_file")), text(entry, "frame_sha256"), uid);
    check_frame(&frame, entry, renderer);
    let ids = token_ids(&frame["input_token_ids"]);
    assert_eq!(ids.len(), usize::try_from(number(&frame, "framed_count")).unwrap());
    check_ids(&ids, entry);
    let request = GenerationRequest {
        request_id: PHASES[i].into(),
        prompt: text(&frame, "framed_prompt").to_owned(),
        max_output_tokens: CAP,
        temperature_milli: 0,
        sampling: Default::default(),
    };
    // Actual admitted tokenizer, never trust supplied count/IDs as a producer.
    assert_eq!(prepare_prompt(tokenizer, &request, 262144).expect("genuine public frame tokenization refused"), ids);
    assert!(earlier.iter().all(|old| old.ids != ids && old.request.prompt != request.prompt));
    Case { request, ids, admission: entry.clone() }
}
fn admit(tokenizer: &Tokenizer, manifest: &Value) -> Vec<Case> {
    let renderer = admit_manifest_header(manifest);
    let entries = manifest["cases"].as_array().expect("five public cases required");
    assert_eq!(entries.len(), CASE_COUNT);
    let mut cases: Vec<Case> = Vec::new();
    let uid = std::fs::metadata(path("LELEKA_STRA169_PAIR_OUTPUT")).unwrap().uid();
    for (i, entry) in entries.iter().enumerate() {
        let case = admit_case((i, entry), (tokenizer, &renderer, uid), &cases);
        cases.push(case);
    }
    assert!(serde_json::to_vec(manifest).unwrap().len() <= 32768);
    cases
}
/// Run case `i` on a fresh target and draft, then preserve its completed record BEFORE the next arm.
fn run_case(
    inputs: &mut Inputs<'_, '_, '_>,
    (root, policy): (&std::path::Path, &'static str),
    (i, case): (usize, &Case),
) -> Arm {
    let arm = inputs.arm(
        &case.request,
        &case.ids,
        EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
        PHASES[i],
    );
    // Original arm has drained/joined the consumer and dropped pending draft
    // and actual target session. Preserve this completed record BEFORE next arm.
    save(
        root,
        &format!("CASE-{}.json", i + 1),
        &json!({"admission":case.admission,"actual":arm.json(PHASES[i], policy)}),
    );
    arm
}
pub(super) fn run_on_loaded(inputs: &mut Inputs<'_, '_, '_>, file: &std::path::Path, digest: &str) -> FiveCaseReport {
    run_on_loaded_with_policy(inputs, file, digest, POLICY)
}
pub(super) fn run_on_loaded_with_policy(
    inputs: &mut Inputs<'_, '_, '_>,
    file: &std::path::Path,
    digest: &str,
    policy: &'static str,
) -> FiveCaseReport {
    assert_eq!(env::var("LELEKA_STRA169_RUN_FIVE_PUBLIC_CASES").as_deref(), Ok("yes"));
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    let uid = root.metadata().unwrap().uid();
    let manifest = pinned_json(file, digest, uid);
    let cases = admit(inputs.tokenizer, &manifest);
    let admission = json!({"case_manifest_sha256":digest,"manifest":manifest,
        "actual_bound_tokenizer_reproduced_all_ids":true,"model_digest":MODEL_DIGEST,
        "profile":KAR_MTP_PROFILE,"context_tokens":262144,"output_cap":CAP,"temperature_milli":0});
    save(&root, "FIVE-CASE-ADMISSION.json", &admission);
    let mut report = FiveCaseReport { arms: Vec::new(), admission, boundary_error: None, policy };
    for (i, case) in cases.iter().enumerate() {
        let arm = run_case(inputs, (&root, policy), (i, case));
        let valid = completed_boundary(&arm);
        report.arms.push(arm);
        if !valid {
            report.boundary_error = Some("completed_length_usage_prefix");
            break;
        }
    }
    report
}
