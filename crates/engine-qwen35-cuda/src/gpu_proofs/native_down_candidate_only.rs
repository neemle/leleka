//! Candidate-only PUBLIC quality proof against one retained actual Native arm.
//! Historical wall time is never used as an A/B measurement.
use super::*;
use serde_json::{Value, json};
use std::{
    env,
    fs::OpenOptions,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};
// EXACT existing daemon pure renderer, Effort::None. No hand-built ChatML.
#[path = "../../../../crates/gateway-text/src/prompt.rs"]
#[allow(dead_code)]
mod public_renderer;
const ARTIFACT_CAP: usize = 16 * 1024 * 1024;
static ARTIFACT_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn reserve_artifacts(bytes: usize) -> std::io::Result<()> {
    ARTIFACT_BYTES
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            current
                .checked_add(bytes)
                .filter(|next| *next <= ARTIFACT_CAP)
        })
        .map(|_| ())
        .map_err(|_| std::io::Error::other("whole public pair artifact cap exceeded"))
}
const DEVICE_BUDGET: usize = 28 * 1024 * 1024 * 1024;
const CAP: u32 = 32;
fn path(name: &str) -> PathBuf {
    env::var_os(name)
        .map(PathBuf::from)
        .expect("missing ROOT-owned public pair path")
}
fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
fn save(root: &std::path::Path, name: &str, value: &Value) {
    let bytes = serde_json::to_vec(value).expect("public pair JSON encoding failed");
    assert!(bytes.len() <= 1024 * 1024);
    reserve_artifacts(
        bytes
            .len()
            .checked_add(1)
            .expect("JSON newline extent overflow"),
    )
    .expect("whole public pair serialized budget exceeded");
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(root.join(name))
        .expect("fresh public pair output required");
    f.write_all(&bytes).unwrap();
    f.write_all(b"\n").unwrap();
    f.sync_data().unwrap();
}
fn cache(
    m: crate::qwen_forward::moe_weight_cache::WeightCacheCounters,
    d: crate::qwen_forward::dense_weight_cache::DenseCacheCounters,
) -> CacheCounts {
    CacheCounts {
        expert_hits: m.hits,
        expert_misses: m.misses,
        expert_source_bytes: m.read_bytes,
        expert_upload_bytes: m.upload_bytes,
        expert_eviction_bytes: m.eviction_bytes,
        dense_hits: d.hits,
        dense_source_bytes: d.read_bytes,
        dense_upload_bytes: d.upload_bytes,
    }
}
fn cache_json(c: CacheCounts) -> Value {
    json!({"expert_hits":c.expert_hits,"expert_misses":c.expert_misses,"expert_source_bytes":c.expert_source_bytes,"expert_upload_bytes":c.expert_upload_bytes,"expert_eviction_bytes":c.expert_eviction_bytes,"dense_hits":c.dense_hits,"dense_source_bytes":c.dense_source_bytes,"dense_upload_bytes":c.dense_upload_bytes})
}
fn request(tokenizer: &Tokenizer) -> (GenerationRequest, Vec<u32>, Value) {
    let instructions = "Use only the public document. Preserve the requested word order.";
    for lines in 1..=64 {
        let mut document = String::from(
            "PUBLIC deterministic evaluation document; no private agent content.\nTicket LV-17 is READY.\n",
        );
        for index in 0..lines {
            document.push_str(&format!(
                "Record {index}: LV-17 has priority 3; status READY; owner PUBLIC.\n"
            ));
        }
        document.push_str("Return this public sequence once, without explanation: amber birch cedar delta elm fern grove hazel iris jade kelp lake moss north oak pine quartz reed sage thyme umber vale willow xenon yew zinc amber birch cedar delta elm fern.");
        let prompt = public_renderer::render(
            &[
                public_renderer::Message {
                    role: public_renderer::Role::System,
                    content: instructions,
                    reasoning: None,
                    parts: None,
                },
                public_renderer::Message {
                    role: public_renderer::Role::User,
                    content: &document,
                    reasoning: None,
                    parts: None,
                },
            ],
            public_renderer::Effort::None,
        )
        .expect("actual daemon public renderer refused");
        let req = GenerationRequest {
            request_id: "public-paired-owner-generation".into(),
            prompt,
            max_output_tokens: CAP,
            temperature_milli: 0, sampling: Default::default(),
        };
        let ids = prepare_prompt(tokenizer, &req, 262144)
            .expect("actual pinned tokenizer refused public frame");
        if (193..=256).contains(&ids.len()) {
            let canonical = json!({"model":"pinned-native-model","instructions":instructions,"input":document,"tools":[],"max_output_tokens":CAP,"temperature":0,"stream":true,"store":false});
            return (req, ids, canonical);
        }
        assert!(
            ids.len() <= 256,
            "public framing jumped past the predeclared193..256 intake; do not fit a token surrogate"
        );
    }
    panic!("public framed193..256 token request unavailable");
}
struct Arm {
    measurement: EvaluationMeasurement,
    text: String,
    usage: Usage,
    reason: FinishReason,
    request_wall: Duration,
    first_text: Option<Duration>,
}
impl Arm {
    fn json(&self, phase: &str, policy: &str) -> Value {
        let windows: Vec<_> = self.measurement.windows.iter().map(|w| json!({"draft_steps":w.draft_steps,"verified_ids":w.verified_ids,"verified_count":w.verified_count,"authoritative_eos":w.authoritative_eos,"accepted_non_eos_drafts":w.accepted_non_eos_drafts})).collect();
        json!({"phase":phase,"execution_policy":policy,"input_token_ids":self.measurement.input_token_ids,"output_token_ids":self.measurement.output_token_ids,"retained_prefix_tokens":self.measurement.retained_prefix_tokens,"prefill_ns":u64::try_from(self.measurement.prefill.as_nanos()).unwrap(),"decode_ns":u64::try_from(self.measurement.decode.as_nanos()).unwrap(),"request_wall_ns":u64::try_from(self.request_wall.as_nanos()).unwrap(),"first_text_ns":self.first_text.map(|d|u64::try_from(d.as_nanos()).unwrap()),"wall_boundary":"immediately before generate_mtp_resume through terminal, actual channel EOF and consumer join; excludes session teardown and helpers", "windows":windows,"cache_before":cache_json(self.measurement.cache_before),"cache_after":cache_json(self.measurement.cache_after),"completed":self.measurement.completed,"stopped":self.measurement.stopped,"terminal_published":self.measurement.terminal_published,"text":self.text,"usage":{"input_tokens":self.usage.input_tokens,"output_tokens":self.usage.output_tokens,"reused_input_tokens":self.usage.reused_input_tokens},"finish_reason":format!("{:?}",self.reason)})
    }
    fn offered(&self) -> usize {
        self.measurement.windows.iter().map(|w| w.draft_steps).sum()
    }
}
struct Inputs<'a, 'ctx, 'driver> {
    binding: &'a ModelBinding,
    output: &'a OutputStage<'ctx, 'driver>,
    kar: &'a mut KarPleCache<'ctx>,
    moe: &'a mut MoeWeightCache<'ctx>,
    dense: &'a DenseWeightCache<'ctx>,
    tokenizer: &'a Tokenizer,
    context: &'a Rc<leleka_cuda_driver::Context<'ctx>>,
    eos: u32,
    shared: Shared,
}
impl Inputs<'_, '_, '_> {
    fn arm(
        &mut self,
        req: &GenerationRequest,
        ids: &[u32],
        execution: EvaluationExecution,
        phase: &'static str,
    ) -> Arm {
        eprintln!(
            "PUBLIC arm-start phase={phase} is_native_control={} allocated={} budget={}",
            execution == EvaluationExecution::Native,
            self.context.allocated_bytes(),
            self.context.budget_bytes()
        );
        // Fresh genuine target state and fresh actual decoder. No position reset,
        // invented prefix, checkpoint reuse or cached-token count substitution.
        let mut session =
            QwenSession::for_binding_on_shared_device(self.binding, Rc::clone(self.context));
        let cancel = AtomicBool::new(false);
        let (sink, mut stream) =
            GenerationSink::bounded_channel(QUEUE).expect("actual pair channel refused");
        let drain = thread::spawn(move || {
            let mut text = String::new();
            let mut usage = None;
            let mut terminal = None;
            let mut first_text_at = None;
            while let Some(event) = stream.recv().expect("pair stream missing terminal") {
                match event {
                    GenerationEvent::TextDelta { text: delta } => {
                        if !delta.is_empty() && first_text_at.is_none() {
                            first_text_at = Some(Instant::now());
                        }
                        assert!(text.len() + delta.len() <= FRAME_LIMIT);
                        text.push_str(&delta);
                    }
                    GenerationEvent::Usage(value) => {
                        assert!(usage.replace(value).is_none());
                    }
                    GenerationEvent::Terminal(value) => {
                        assert!(terminal.replace(value).is_none());
                    }
                    GenerationEvent::ToolCallDelta { .. } => {
                        panic!("text-only public pair emitted unexpected typed tool")
                    }
                }
            }
            (text, usage, terminal, first_text_at)
        });
        let before = cache(self.moe.counters(), self.dense.counters());
        let recorder =
            std::cell::RefCell::new(measurement::Recorder::new(ids, req.max_output_tokens));
        let mut pending = None;
        let request_started = Instant::now();
        let result = generate_mtp_resume(
            Generation {
                measurement: Some(&recorder),
                execution,
                binding: self.binding,
                output: self.output,
                kar_cache: Some(&mut *self.kar),
                moe_cache: &mut *self.moe,
                dense_cache: self.dense,
                session: &mut session,
                tokenizer: self.tokenizer,
                sink: &sink,
                cancel: &cancel,
                shared: &self.shared,
                context_tokens: 262144,
                eos: self.eos,
                mtp: true, clock: SystemClock,
            },
            ids,
            req.max_output_tokens,
            None,
            &mut pending,
        );
        let (reason, usage) = match result {
            Ok(value) => value,
            Err(failure) => {
                let terminal = match failure {
                    GenerationFailure::Cancelled => GenerationTerminal::Cancelled,
                    GenerationFailure::Backend(error) => GenerationTerminal::Failed {
                        code: error.code,
                        message: error.message,
                        retryable: false,
                    },
                };
                let diagnostic = format!("{terminal:?}");
                let published = emit_terminal(&sink, terminal.clone(), &SystemClock).is_ok();
                drop(sink);
                let joined = drain.join();
                let consumer_failed = joined.is_err();
                let (text, seen_usage, seen_terminal, first_text_at) = joined.unwrap_or_default();
                let request_wall = request_started.elapsed();
                let progress = recorder.borrow();
                let (output_ids, window_count, prefill_completed) = progress.diagnostic_progress();
                save(
                    &path("LELEKA_STRA169_PAIR_OUTPUT"),
                    "GENERATION-FAILURE.json",
                    &json!({"terminal":diagnostic,"terminal_published":published,"terminal_seen_matches":seen_terminal.as_ref()==Some(&terminal),"consumer_failed":consumer_failed,"usage_seen":seen_usage.map(|u|json!({"input_tokens":u.input_tokens,"output_tokens":u.output_tokens,"reused_input_tokens":u.reused_input_tokens})),"public_text":text,"text_bytes":text.len(),"actual_observed_output_ids":output_ids,"window_count":window_count,"prefill_completed":prefill_completed,"phase":phase,"request_wall_ns":u64::try_from(request_wall.as_nanos()).unwrap(),"first_text_ns":first_text_at.map(|at|u64::try_from(at.duration_since(request_started).as_nanos()).unwrap()),"allocated_at_failure":self.context.allocated_bytes(),"device_budget_bytes":self.context.budget_bytes(),"is_native_control":execution==EvaluationExecution::Native}),
                );
                eprintln!("PUBLIC generation terminal={diagnostic}");
                panic!("actual public pair generation failed; bounded failure artifact retained");
            }
        };
        let terminal = GenerationTerminal::Completed {
            reason: reason.clone(),
            usage: usage.clone(),
        };
        let published = emit_terminal(&sink, terminal.clone(), &SystemClock).is_ok();
        drop(sink);
        let (text, seen_usage, seen_terminal, first_text_at) =
            drain.join().expect("actual pair consumer failed");
        let request_wall = request_started.elapsed();
        let first_text = first_text_at.map(|at| at.duration_since(request_started));
        assert!(published && seen_terminal.as_ref() == Some(&terminal));
        assert!(seen_usage.as_ref() == Some(&usage));
        assert!(!cancel.load(Ordering::Acquire));
        assert!(self.shared.ready.load(Ordering::Acquire));
        assert!(!self.shared.shutdown.load(Ordering::Acquire));
        drop(pending);
        drop(session);
        let measured = recorder
            .into_inner()
            .finish(
                before,
                cache(self.moe.counters(), self.dense.counters()),
                true,
                matches!(reason, FinishReason::Stop),
                published,
                Some((
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.reused_input_tokens,
                )),
            )
            .expect("actual owner measurement refused");
        assert_eq!(measured.input_token_ids, ids);
        assert_eq!(measured.retained_prefix_tokens, 0);
        Arm {
            measurement: measured,
            text,
            usage,
            reason,
            request_wall,
            first_text,
        }
    }
}
fn metadata() -> Value {
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000 | 0x800)
        .open(path("LELEKA_STRA169_PAIR_METADATA"))
        .expect("ROOT public measurement metadata required");
    assert!(f.metadata().unwrap().is_file());
    let mut b = Vec::new();
    std::io::Read::by_ref(&mut f)
        .take(16385)
        .read_to_end(&mut b)
        .unwrap();
    assert!(b.len() <= 16384);
    assert_eq!(
        sha(&b),
        env::var("LELEKA_STRA169_PAIR_METADATA_SHA")
            .expect("ROOT exact public metadata digest required")
    );
    let value: Value = serde_json::from_slice(&b).unwrap();
    let o = value.as_object().expect("public metadata object required");
    for key in [
        "engine_source_sha256",
        "evaluation_binary_sha256",
        "gpu",
        "driver",
        "cuda",
        "power_limit_w",
        "clocks",
        "context_tokens",
    ] {
        assert!(
            o.get(key).is_some_and(|v| !v.is_null()),
            "actual hardware/profile metadata required"
        );
    }
    assert!(o.keys().all(|k| {
        [
            "engine_source_sha256",
            "evaluation_binary_sha256",
            "gpu",
            "driver",
            "cuda",
            "power_limit_w",
            "clocks",
            "context_tokens",
        ]
        .contains(&k.as_str())
    }));
    assert_eq!(o["context_tokens"], json!(262144));
    value
}
const BASELINE_SHA: &str = "4d61ee949d37a738500c889f23f07310b6d75c7c8dfe5f50173eceafe1882fbe";
struct Baseline {
    input_ids: Vec<u32>,
    output_ids: Vec<u32>,
    text: String,
}
fn token_ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("actual baseline token array missing")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("baseline token is not u32")).unwrap())
        .collect()
}
fn baseline() -> Baseline {
    // This is the retained completed Native arm, not the failed whole campaign.
    // Root separately retains its source/model/request transfer provenance.
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000 | 0x800)
        .open(path("LELEKA_STRA169_NATIVE_BASELINE"))
        .expect("sealed retained Native baseline required");
    assert!(f.metadata().unwrap().is_file());
    let mut bytes = Vec::new();
    std::io::Read::by_ref(&mut f)
        .take(65537)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 65536);
    assert_eq!(sha(&bytes), BASELINE_SHA);
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["phase"], json!("warm"));
    assert_eq!(
        v["execution_policy"],
        json!("native64-same-dual-cache-retained-mtp-kv")
    );
    assert_eq!(v["completed"], json!(true));
    assert_eq!(v["terminal_published"], json!(true));
    assert_eq!(v["stopped"], json!(false));
    assert_eq!(v["finish_reason"], json!("Length"));
    assert_eq!(v["retained_prefix_tokens"], json!(0));
    assert_eq!(
        v["usage"],
        json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0})
    );
    let input_ids = token_ids(&v["input_token_ids"]);
    let output_ids = token_ids(&v["output_token_ids"]);
    assert_eq!(input_ids.len(), 202);
    assert_eq!(output_ids.len(), 32);
    let text = v["text"].as_str().unwrap().to_owned();
    assert!(text.len() <= FRAME_LIMIT);
    // Validate actual active window witnesses, excluding unused padding IDs.
    let mut active = Vec::new();
    let mut offered = 0u64;
    let mut accepted = 0u64;
    for w in v["windows"].as_array().unwrap() {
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
        offered += steps;
        accepted += matched;
    }
    assert_eq!(active.len(), 31);
    assert_eq!(active, output_ids[..31]);
    assert_eq!(offered, 31);
    assert_eq!(accepted, 23);
    Baseline {
        input_ids,
        output_ids,
        text,
    }
}
fn checked_candidate_window_prefix(windows: &[WindowWitness], output_ids: &[u32]) -> (usize, usize) {
    assert!(!output_ids.is_empty());
    let mut active = Vec::new();
    let mut offered = 0usize;
    let mut accepted = 0usize;
    for (index, w) in windows.iter().enumerate() {
        assert!((1..=4).contains(&w.verified_count));
        assert!(!w.authoritative_eos);
        assert_eq!(w.accepted_non_eos_drafts, w.verified_count - 1);
        if w.draft_steps == 0 {
            // generate_mtp_resume reserves one final public authoritative token
            // outside the windows. Only its preceding single anchor can have
            // no available draft capacity. Padding is never an output token.
            assert_eq!(index + 1, windows.len());
            assert_eq!(w.verified_count, 1);
            assert_eq!(w.accepted_non_eos_drafts, 0);
            assert_eq!(active.len() + 1, output_ids.len() - 1);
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
fn candidate_windows(candidate: &Arm) -> (usize, usize) {
    let counts = checked_candidate_window_prefix(&candidate.measurement.windows, &candidate.measurement.output_token_ids);
    assert_eq!(counts.0, candidate.offered());
    counts
}
#[test]
fn cap_final_zero_draft_anchor_is_only_last_verified_prefix_before_final_public_token() {
    fn window(steps: usize, ids: [u32; 4], count: usize) -> WindowWitness {
        WindowWitness { draft_steps: steps, verified_ids: ids, verified_count: count,
            authoritative_eos: false, accepted_non_eos_drafts: count - 1 }
    }
    let prefix = window(2, [10, 11, 12, 999], 3);
    let last = window(0, [13, 998, 997, 996], 1);
    let outputs = [10, 11, 12, 13, 14];
    assert_eq!(checked_candidate_window_prefix(&[prefix.clone(), last.clone()], &outputs), (2, 2));
    let original = window(3, [10, 11, 12, 13], 4);
    assert_eq!(checked_candidate_window_prefix(&[original], &outputs), (3, 3));
    for bad in [vec![last.clone(), prefix.clone()], vec![prefix.clone(), last.clone(), last.clone()],
        vec![prefix.clone(), window(0, [13, 14, 0, 0], 2)],
        vec![prefix.clone(), window(0, [999, 0, 0, 0], 1)]] {
        assert!(catch_unwind(AssertUnwindSafe(|| checked_candidate_window_prefix(&bad, &outputs))).is_err());
    }
    assert!(catch_unwind(AssertUnwindSafe(|| checked_candidate_window_prefix(&[prefix, last], &outputs[..4]))).is_err());
}
#[test]
#[ignore = "ROOT candidate-only changed owner proof; retained Native is not replayed"]
fn pinned_new_slowpaths_match_completed_public_output() {
    assert_eq!(
        env::var("LELEKA_STRA169_RUN_PUBLIC_CANDIDATE_ONLY").as_deref(),
        Ok("yes")
    );
    let baseline = baseline();
    let hardware = metadata();
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(
        root.parent().unwrap().canonicalize().unwrap(),
        root.parent().unwrap()
    );
    std::fs::create_dir(&root).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    // Existing identical GDN recurrence was qualified in cdb5ec8a and current15b3.
    // Root runs only the new GDN full-products entry in this component cohort.
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    // Observation only. Missing/invalid inherited FD defers capture refusal;
    // the original later InheritedKarArchive gate remains authoritative.
    let observed_kar = std::fs::File::open(format!("/proc/self/fd/{fd}")).ok();
    let shard0_started = Instant::now();
    let (shard0, expert_capture) = Qwen4ExpArtifact::open_shard0_with_expert_capture(
        &path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0, observed_kar.as_ref(),
    ).expect("pinned shard0 failed");
    let shard0_digest_capture_ns = shard0_started.elapsed().as_nanos();
    drop(observed_kar);
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed");
    let m = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &m.model,
        &m.pre,
        m.tokens.clone(),
        m.merges.clone(),
        m.token_types.clone(),
    )
    .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    let (req, ids, canonical) = request(&tokenizer);
    assert_eq!(ids, baseline.input_ids);
    assert_eq!(ids.len(), 202);
    save(
        &root,
        "BASELINE-ADMISSION.json",
        &json!({"baseline_sha256":BASELINE_SHA,"retained_run":"24993ad2-9c7c-4a90-bfac-3e6e0b5685c1","retained_source_sha256":"ea8b6183c4f9bb5851054f908913d87b06c896c6408e8b737b97da77e3aba7e1","actual_baseline_phase":"warm","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_ids_match":true,"context_tokens":262144,"temperature_milli":0,"max_output_tokens":CAP,"historical_timing_used":false,"baseline_campaign_succeeded":false}),
    );
    save(&root, "PUBLIC-REQUEST.json", &canonical);
    save(
        &root,
        "FRAME.json",
        &json!({"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_prompt":req.prompt,"framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,"framed_count":ids.len(),"model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0}),
    );
    let inherited = InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited sealed KAR failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual KAR MTP binding failed");
    let mut profile_file = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000)
        .open(path("LELEKA_STRA169_EXPERT_PROFILE"))
        .expect("ROOT pinned STRP profile required");
    assert!(profile_file.metadata().unwrap().is_file());
    assert_eq!(profile_file.metadata().unwrap().len(), 196_632);
    let mut profile_bytes = Vec::new();
    profile_bytes
        .try_reserve_exact(196_632)
        .expect("bounded profile allocation failed");
    Read::by_ref(&mut profile_file)
        .take(196_633)
        .read_to_end(&mut profile_bytes)
        .unwrap();
    assert_eq!(profile_bytes.len(), 196_632);
    crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&profile_bytes)
        .expect("pure pinned profile admission failed before Driver");
    // Selected fresh binding only, before Driver/profile/session publication.
    let bank_started = Instant::now();
    let bank_admission = binding
        .adopt_resident_expert_capture(expert_capture)
        .expect("actual resident expert RAM bank admission failed");
    let bank_load_ns = bank_started.elapsed().as_nanos();
    let r = bank_admission;
    save(
        &root,
        "BANK-ADMISSION.json",
        &json!({"load_ns":bank_load_ns,"shard0_digest_capture_ns":shard0_digest_capture_ns,"source_transport":"same-fd-full-sha-opaque-capture","report":json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true})}),
    );
    // Reuse the already verified bound tokenizer; no long request or Native inference.
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = driver.version();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let output = OutputStage::load_compact(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    // Profile admission observes all eager Dense/QSA/router and MTP owners.
    let dense = DenseWeightCache::new_qsa_selected_router_gr_batch(&binding, context.as_ref()).unwrap();
    let preload_started = Instant::now();
    let mut moe = MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input(
        &binding,
        context.as_ref(),
        &profile_bytes,
    )
    .unwrap();
    let preload_ns = preload_started.elapsed().as_nanos();
    drop(profile_file);
    drop(profile_bytes);
    // Only the changed direct Down proof shares this model load.
    // The unchanged, previously qualified GDN helper is not repeated.
    let mut direct_down_report = None;
    let candidate = catch_unwind(AssertUnwindSafe(|| {
        let mut proof_session =
            QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        direct_down_report = Some(
            QwenForward::test_direct_down_on_loaded(
                &binding,
                &context,
                &mut proof_session,
                &mut kar,
                &mut moe,
                &dense,
            )
            .expect("actual original-first direct Down packet proof failed"),
        );
        drop(proof_session);
        let mut inputs = Inputs {
            binding: &binding,
            output: &output,
            kar: &mut kar,
            moe: &mut moe,
            dense: &dense,
            tokenizer: &tokenizer,
            context: &context,
            eos,
            shared: Shared {
                ready: AtomicBool::new(true),
                shutdown: AtomicBool::new(false),
                active: Mutex::new(None),
            },
        };
        crate::qwen_forward::owner_wall_profile::arm()
            .expect("actual owner wall profile admission failed");
        inputs.arm(
            &req,
            &ids,
            EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            "candidate-only-new-slowpaths-fixed-draft-selected-QSA-queued-target-shared-tail-pinned-profile-spill-router-scratch",
        )
    }));
    let disabled = crate::qwen_forward::oracle_capture::disable(&output);
    let shared_tail_rows = moe.test_shared_tail_witness();
    let lru_witness = moe.test_lru_witness();
    let lru_metadata_bytes = moe.test_lru_metadata_bytes();
    let profile_witness = moe.test_profile_witness();
    let profile_json = profile_witness.as_ref().ok().map(|w| {
        json!({
            "profile_sha256":"8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            "complete_pinned_experts":w.prefix,"pinned_bytes":w.pinned_bytes,"spill_bytes":w.spill_bytes,
        "post_preload_source_read_bytes_including_shared":w.post_preload_read_bytes,
        "post_preload_upload_bytes_including_shared":w.post_preload_upload_bytes,
            "spill_reserve":w.spill_reserve,"largest_triplet":w.largest_triplet,
            "metadata_bytes":w.metadata_bytes,"main_slot_limit":w.main_slot_limit,
            "fixed_resident_upload_bytes_before_profile":w.fixed_resident_upload_bytes,"pinned_hits":w.pinned_hits,"spill_hits":w.spill_hits,
            "spill_misses":w.spill_misses,"preload_read_bytes":w.preload_read_bytes,
            "preload_upload_bytes":w.preload_upload_bytes,"preload_ns":preload_ns,
            "preload_in_generation_timing":false,"normal_defaults_changed":false
        })
    });
    let mtp_input_completions = moe.test_mtp_input_completions();
    let moe_closed = moe.close();
    let router_rows = dense.test_router_witness();
    let gr_batch_completions = dense.test_gr_batch_completions();
    let dense_closed = dense.close();
    drop(kar);
    let compact_head_completions = output.test_compact_completions();
    drop(output);
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(c) => Some(c.close()),
        Err(c) => {
            drop(c);
            None
        }
    };
    let bank_after = binding.resident_expert_source_report();
    drop(binding);
    drop(inherited);
    let owner_wall_profile = crate::qwen_forward::owner_wall_profile::drain();
    let cleanup_artifact = catch_unwind(AssertUnwindSafe(|| {
        let profile_rows = owner_wall_profile.as_ref().ok().map(|samples| {
            samples.iter().map(|sample| json!({
                "label":sample.label,"attempted_scope_count":sample.count,
                "inclusive_owner_wall_ns":sample.total_ns,"max_scope_ns":sample.max_ns
            })).collect::<Vec<_>>()
        });
        save(
            &root,
            "OWNER-WALL.json",
            &json!({"schema":1,"valid":owner_wall_profile.is_ok(),
                "error":owner_wall_profile.as_ref().err(),"rows":profile_rows,
                "metadata":hardware,"owner_output_directory":root,
                "cache_before":candidate.as_ref().ok().map(|arm|cache_json(arm.measurement.cache_before)),
                "cache_after":candidate.as_ref().ok().map(|arm|cache_json(arm.measurement.cache_after)),
                "scope":"six fixed producer categories during actual owner generation; excludes loading, preload and helper",
                "drained_after_all_attempted_teardown":true,
                "counts":"attempted mixed scalar/group/role/drain invocations, including errors; not products or tokens",
                "clock":"inclusive CPU owner wall with existing completion waits; not GPU service time",
                "nested_totals_not_additive":true,"complete_request_accounting":false,
                "overhead":"one Instant pair and bounded TLS accounting per armed invocation; diagnostic run has instrumentation overhead",
                "additional_cuda_calls":0,"additional_tensor_reads":0,
                "performance_acceptance":false}),
        );
        if let Ok(Some(r)) = bank_after {
            save(
                &root,
                "BANK-COPIES.json",
                &json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true}),
            );
        }
        save(
            &root,
            "CLEANUP.json",
            &json!({"oracle_disabled":disabled.is_ok(),"moe_closed":moe_closed.is_ok(),"dense_closed":dense_closed.is_ok(),"synchronized":synchronized.is_ok(),"allocated":allocated,"context_closed":matches!(&closed,Some(Ok(()))),"generation_succeeded":candidate.is_ok(),"actual_pinned_profile":profile_json,"actual_queued_shared_tail_rows":shared_tail_rows,"actual_mtp_input_completions":mtp_input_completions,"actual_compact_head_completions":compact_head_completions,"actual_gr_batch_inject_completions":gr_batch_completions,"actual_lru_index":{"victim_lookups":lru_witness.0,"metadata_updates":lru_witness.1,"removals":lru_witness.2,"metadata_bytes":lru_metadata_bytes.as_ref().ok().copied()},"actual_router_scratch_rows":router_rows.as_ref().ok(),"actual_router_scratch_reuses":router_rows.as_ref().ok().map(|rows| rows.saturating_sub(1))}),
        );
    }));
    let candidate = match candidate {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    if let Err(secondary) = cleanup_artifact {
        resume_unwind(secondary);
    }
    save(
        &root,
        "CANDIDATE.json",
        &candidate.json(
            "candidate-only",
            "integer-gu-native-down-retained-gr256-kv-only",
        ),
    );
    assert!(disabled.is_ok() && moe_closed.is_ok() && dense_closed.is_ok() && synchronized.is_ok());
    assert_eq!(allocated, 0);
    assert!(matches!(closed, Some(Ok(()))));
    assert!(owner_wall_profile.is_ok(), "actual owner wall profile drain failed");
    direct_down_report
        .expect("loaded direct Down report missing")
        .assert_after_teardown();
    assert!(
        profile_witness.is_ok_and(|w| w.prefix > 0
            && w.pinned_hits > 0
            && w.metadata_bytes <= 16 * 1024 * 1024),
        "actual bounded pinned profile owner/hit witness missing"
    );
    // Quality assertions follow every attempted teardown and preserve a primary
    // generation panic/error. There is no Native call or historical timing ratio.
    assert!(gr_batch_completions > 0, "actual retained GR batch injection did not complete");
    assert!(compact_head_completions > 0, "actual compact full-vocabulary head did not complete");
    assert!(mtp_input_completions > 0, "actual completed MTP input queue was not executed");
    assert!(
        shared_tail_rows > 0,
        "actual queued target shared tail was not executed"
    );
    assert!(
        router_rows.as_ref().is_ok_and(|rows| *rows > 1),
        "actual router scratch was not reused"
    );
    assert!(
        lru_witness.0 > 0 && lru_witness.1 > 0 && lru_witness.2 > 0,
        "actual indexed lookup/update/removal path was not exercised"
    );
    assert!(
        lru_metadata_bytes.is_ok_and(|bytes| bytes > 0 && bytes <= 16 * 1024 * 1024),
        "bounded actual index metadata charge missing"
    );
    let (offered, accepted) = candidate_windows(&candidate);
    let parity = candidate.measurement.output_token_ids == baseline.output_ids
        && candidate.text == baseline.text
        && matches!(candidate.reason, FinishReason::Length)
        && candidate.usage.input_tokens == 202
        && candidate.usage.output_tokens == 32
        && candidate.usage.reused_input_tokens == 0;
    save(
        &root,
        "QUALITY.json",
        &json!({"scope":"one fresh candidate owner generation compared with retained completed actual Native arm; excludes historical paired timing","baseline_sha256":BASELINE_SHA,"model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"hardware":hardware,"actual_cuda_driver_version":driver_version,"context_tokens":262144,"framed_tokens":ids.len(),"output_cap":CAP,"same_request_token_ids":true,"greedy_output_ids_text_finish_usage_equal":parity,"actual_pinned_profile":profile_json,"actual_queued_shared_tail_rows":shared_tail_rows,"actual_mtp_input_completions":mtp_input_completions,"actual_compact_head_completions":compact_head_completions,"actual_gr_batch_inject_completions":gr_batch_completions,"actual_lru_index":{"victim_lookups":lru_witness.0,"metadata_updates":lru_witness.1,"removals":lru_witness.2,"metadata_bytes":lru_metadata_bytes.as_ref().ok().copied()},"actual_router_scratch_rows":router_rows.as_ref().ok(),"actual_router_scratch_reuses":router_rows.as_ref().ok().map(|rows| rows.saturating_sub(1)),"actual_mtp_offered":offered,"actual_non_eos_drafts_accepted":accepted,"completed":candidate.measurement.completed,"terminal_published":candidate.measurement.terminal_published,"retained_prefix_tokens":candidate.measurement.retained_prefix_tokens,"cache_state":"fresh target+draft sessions after original-first changed direct Down layer0 helper; helper-warmed kernel/module/L0 scratch/KAR row-source/MoE expert-cache; actual generation cache_before measured after that helper; ranked prefix/preload separately reported, not cold hardware","historical_speed_ratio":null,"GateC":false,"GateD":false,"HTTP_endagent_speed_claim":false,"longcontext_170K":false,"allocated":allocated,"cleanup_complete":true}),
    );
    assert!(candidate.measurement.completed && candidate.measurement.terminal_published);
    assert_eq!(candidate.measurement.retained_prefix_tokens, 0);
    assert!(
        offered > 0 && accepted > 0,
        "actual candidate must offer and accept MTP drafts"
    );
    assert!(
        parity,
        "candidate differs from retained actual Native output/finish/Usage"
    );
    eprintln!(
        "PUBLIC candidate-only framed={} output={} offered={offered} accepted={accepted} parity=true allocated=0 historical_speed_ratio=null",
        ids.len(),
        candidate.measurement.output_token_ids.len()
    );
}

// Private framing only; Root owns the unchanged five-case consumer/caller.
#[path = "fivecase_frames.rs"]
mod fivecase_frames;
impl Inputs<'_, '_, '_> {
    fn prepare_five_public_frames(&self) -> (PathBuf, String) {
        fivecase_frames::prepare(self)
    }
}

// Private loaded-owner helper; Root supplies sealed genuine tokenizer frames.
#[path = "fivecase_runtime.rs"]
mod fivecase_runtime;
impl Inputs<'_, '_, '_> {
    fn arm_five_public_cases(
        &mut self,
        manifest: &std::path::Path,
        manifest_sha256: &str,
    ) -> fivecase_runtime::FiveCaseReport {
        fivecase_runtime::run_on_loaded(self, manifest, manifest_sha256)
    }
}

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_one_loaded_owner() {
    assert_eq!(
        env::var("LELEKA_STRA169_RUN_PUBLIC_CANDIDATE_ONLY").as_deref(),
        Ok("yes")
    );
    let baseline = baseline();
    let hardware = metadata();
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(
        root.parent().unwrap().canonicalize().unwrap(),
        root.parent().unwrap()
    );
    std::fs::create_dir(&root).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    // Existing identical GDN recurrence was qualified in cdb5ec8a and current15b3.
    // Root runs only the new GDN full-products entry in this component cohort.
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    // Observation only. Missing/invalid inherited FD defers capture refusal;
    // the original later InheritedKarArchive gate remains authoritative.
    let observed_kar = std::fs::File::open(format!("/proc/self/fd/{fd}")).ok();
    let shard0_started = Instant::now();
    let (shard0, expert_capture) = Qwen4ExpArtifact::open_shard0_with_expert_capture(
        &path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0, observed_kar.as_ref(),
    ).expect("pinned shard0 failed");
    let shard0_digest_capture_ns = shard0_started.elapsed().as_nanos();
    drop(observed_kar);
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed");
    let m = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &m.model,
        &m.pre,
        m.tokens.clone(),
        m.merges.clone(),
        m.token_types.clone(),
    )
    .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    let (req, ids, canonical) = request(&tokenizer);
    assert_eq!(ids, baseline.input_ids);
    assert_eq!(ids.len(), 202);
    save(
        &root,
        "BASELINE-ADMISSION.json",
        &json!({"baseline_sha256":BASELINE_SHA,"retained_run":"24993ad2-9c7c-4a90-bfac-3e6e0b5685c1","retained_source_sha256":"ea8b6183c4f9bb5851054f908913d87b06c896c6408e8b737b97da77e3aba7e1","actual_baseline_phase":"warm","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_ids_match":true,"context_tokens":262144,"temperature_milli":0,"max_output_tokens":CAP,"historical_timing_used":false,"baseline_campaign_succeeded":false}),
    );
    save(&root, "PUBLIC-REQUEST.json", &canonical);
    save(
        &root,
        "FRAME.json",
        &json!({"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_prompt":req.prompt,"framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,"framed_count":ids.len(),"model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0}),
    );
    let inherited = InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited sealed KAR failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual KAR MTP binding failed");
    let mut profile_file = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000)
        .open(path("LELEKA_STRA169_EXPERT_PROFILE"))
        .expect("ROOT pinned STRP profile required");
    assert!(profile_file.metadata().unwrap().is_file());
    assert_eq!(profile_file.metadata().unwrap().len(), 196_632);
    let mut profile_bytes = Vec::new();
    profile_bytes
        .try_reserve_exact(196_632)
        .expect("bounded profile allocation failed");
    Read::by_ref(&mut profile_file)
        .take(196_633)
        .read_to_end(&mut profile_bytes)
        .unwrap();
    assert_eq!(profile_bytes.len(), 196_632);
    crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&profile_bytes)
        .expect("pure pinned profile admission failed before Driver");
    // Selected fresh binding only, before Driver/profile/session publication.
    let bank_started = Instant::now();
    let bank_admission = binding
        .adopt_resident_expert_capture(expert_capture)
        .expect("actual resident expert RAM bank admission failed");
    let bank_load_ns = bank_started.elapsed().as_nanos();
    let r = bank_admission;
    save(
        &root,
        "BANK-ADMISSION.json",
        &json!({"load_ns":bank_load_ns,"shard0_digest_capture_ns":shard0_digest_capture_ns,"source_transport":"same-fd-full-sha-opaque-capture","report":json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true})}),
    );
    // Reuse the already verified bound tokenizer; no long request or Native inference.
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = driver.version();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let output = OutputStage::load_compact(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    // Profile admission observes all eager Dense/QSA/router and MTP owners.
    let dense = DenseWeightCache::new_qsa_selected_router_gr_batch(&binding, context.as_ref()).unwrap();
    let preload_started = Instant::now();
    let mut moe = MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor(
        &binding,
        context.as_ref(),
        &profile_bytes,
    )
    .unwrap();
    let preload_ns = preload_started.elapsed().as_nanos();
    drop(profile_file);
    drop(profile_bytes);
    // Already qualified DirectDown/components are not replayed. Every case
    // gets a fresh target/draft; one genuine weight/cache owner load is shared.
    let candidate = catch_unwind(AssertUnwindSafe(|| {
        let mut inputs = Inputs {
            binding: &binding,
            output: &output,
            kar: &mut kar,
            moe: &mut moe,
            dense: &dense,
            tokenizer: &tokenizer,
            context: &context,
            eos,
            shared: Shared {
                ready: AtomicBool::new(true),
                shutdown: AtomicBool::new(false),
                active: Mutex::new(None),
            },
        };
        crate::qwen_forward::owner_wall_profile::arm()
            .expect("actual owner wall profile admission failed");
        let (case_manifest, case_manifest_sha) = inputs.prepare_five_public_frames();
        inputs.arm_five_public_cases(&case_manifest, &case_manifest_sha)

    }));
    let disabled = crate::qwen_forward::oracle_capture::disable(&output);
    let shared_tail_rows = moe.test_shared_tail_witness();
    let lru_witness = moe.test_lru_witness();
    let lru_metadata_bytes = moe.test_lru_metadata_bytes();
    let profile_witness = moe.test_profile_witness();
    let profile_json = profile_witness.as_ref().ok().map(|w| {
        json!({
            "profile_sha256":"8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            "complete_pinned_experts":w.prefix,"pinned_bytes":w.pinned_bytes,"spill_bytes":w.spill_bytes,
        "post_preload_source_read_bytes_including_shared":w.post_preload_read_bytes,
        "post_preload_upload_bytes_including_shared":w.post_preload_upload_bytes,
            "spill_reserve":w.spill_reserve,"largest_triplet":w.largest_triplet,
            "metadata_bytes":w.metadata_bytes,"main_slot_limit":w.main_slot_limit,
            "fixed_resident_upload_bytes_before_profile":w.fixed_resident_upload_bytes,"pinned_hits":w.pinned_hits,"spill_hits":w.spill_hits,
            "spill_misses":w.spill_misses,"preload_read_bytes":w.preload_read_bytes,
            "preload_upload_bytes":w.preload_upload_bytes,"preload_ns":preload_ns,
            "preload_in_generation_timing":false,"normal_defaults_changed":false
        })
    });
    let mtp_input_completions = moe.test_mtp_input_completions();
    let moe_closed = moe.close();
    let router_rows = dense.test_router_witness();
    let gr_batch_completions = dense.test_gr_batch_completions();
    let dense_closed = dense.close();
    drop(kar);
    let compact_head_completions = output.test_compact_completions();
    drop(output);
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(c) => Some(c.close()),
        Err(c) => {
            drop(c);
            None
        }
    };
    let bank_after = binding.resident_expert_source_report();
    drop(binding);
    drop(inherited);
    let owner_wall_profile = crate::qwen_forward::owner_wall_profile::drain();
    let cleanup_artifact = catch_unwind(AssertUnwindSafe(|| {
        let profile_rows = owner_wall_profile.as_ref().ok().map(|samples| {
            samples.iter().map(|sample| json!({
                "label":sample.label,"attempted_scope_count":sample.count,
                "inclusive_owner_wall_ns":sample.total_ns,"max_scope_ns":sample.max_ns
            })).collect::<Vec<_>>()
        });
        save(
            &root,
            "OWNER-WALL.json",
            &json!({"schema":1,"valid":owner_wall_profile.is_ok(),
                "error":owner_wall_profile.as_ref().err(),"rows":profile_rows,
                "metadata":hardware,"owner_output_directory":root,
                "cache_before":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"][0]["cache_before"].clone()),
                "cache_after":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"].as_array().unwrap().last().unwrap()["cache_after"].clone()),
                "scope":"six fixed producer categories during actual owner generation; excludes loading, preload and helper",
                "drained_after_all_attempted_teardown":true,
                "counts":"attempted mixed scalar/group/role/drain invocations, including errors; not products or tokens",
                "clock":"inclusive CPU owner wall with existing completion waits; not GPU service time",
                "nested_totals_not_additive":true,"complete_request_accounting":false,
                "overhead":"one Instant pair and bounded TLS accounting per armed invocation; diagnostic run has instrumentation overhead",
                "additional_cuda_calls":0,"additional_tensor_reads":0,
                "performance_acceptance":false}),
        );
        if let Ok(Some(r)) = bank_after {
            save(
                &root,
                "BANK-COPIES.json",
                &json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true}),
            );
        }
        save(
            &root,
            "CLEANUP.json",
            &json!({"oracle_disabled":disabled.is_ok(),"moe_closed":moe_closed.is_ok(),"dense_closed":dense_closed.is_ok(),"synchronized":synchronized.is_ok(),"allocated":allocated,"context_closed":matches!(&closed,Some(Ok(()))),"generation_succeeded":candidate.is_ok(),"actual_pinned_profile":profile_json,"actual_queued_shared_tail_rows":shared_tail_rows,"actual_mtp_input_completions":mtp_input_completions,"actual_compact_head_completions":compact_head_completions,"actual_gr_batch_inject_completions":gr_batch_completions,"actual_lru_index":{"victim_lookups":lru_witness.0,"metadata_updates":lru_witness.1,"removals":lru_witness.2,"metadata_bytes":lru_metadata_bytes.as_ref().ok().copied()},"actual_router_scratch_rows":router_rows.as_ref().ok(),"actual_router_scratch_reuses":router_rows.as_ref().ok().map(|rows| rows.saturating_sub(1))}),
        );
    }));
    let candidate = match candidate {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    if let Err(secondary) = cleanup_artifact {
        resume_unwind(secondary);
    }
    let five_json = candidate.json_after_teardown();
    save(&root, "FIVE-CASE.json", &five_json);
    assert!(disabled.is_ok() && moe_closed.is_ok() && dense_closed.is_ok() && synchronized.is_ok());
    assert_eq!(allocated, 0);
    assert!(matches!(closed, Some(Ok(()))));
    assert!(owner_wall_profile.is_ok(), "actual owner wall profile drain failed");
    assert!(
        profile_witness.is_ok_and(|w| w.prefix > 0
            && w.pinned_hits > 0
            && w.metadata_bytes <= 16 * 1024 * 1024),
        "actual bounded pinned profile owner/hit witness missing"
    );
    // Quality assertions follow every attempted teardown and preserve a primary
    // generation panic/error. There is no Native call or historical timing ratio.
    assert!(gr_batch_completions > 0, "actual retained GR batch injection did not complete");
    assert!(compact_head_completions > 0, "actual compact full-vocabulary head did not complete");
    assert!(mtp_input_completions > 0, "actual completed MTP input queue was not executed");
    assert!(
        shared_tail_rows > 0,
        "actual queued target shared tail was not executed"
    );
    assert!(
        router_rows.as_ref().is_ok_and(|rows| *rows > 1),
        "actual router scratch was not reused"
    );
    assert!(
        lru_witness.0 > 0 && lru_witness.1 > 0 && lru_witness.2 > 0,
        "actual indexed lookup/update/removal path was not exercised"
    );
    assert!(
        lru_metadata_bytes.is_ok_and(|bytes| bytes > 0 && bytes <= 16 * 1024 * 1024),
        "bounded actual index metadata charge missing"
    );
    candidate.assert_after_teardown();
    let first = &five_json["cases"][0];
    assert_eq!(token_ids(&first["input_token_ids"]), baseline.input_ids);
    let parity = token_ids(&first["output_token_ids"]) == baseline.output_ids
        && first["text"].as_str() == Some(baseline.text.as_str())
        && first["finish_reason"] == json!("Length")
        && first["usage"] == json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0});
    save(&root, "QUALITY.json", &json!({"case1_retained_native_parity":parity,
        "quality_against_original17":null,"requires_matching_original_five":true,
        "changed_owner_policy":"digest-capture-queued-input-compact-head-GR-batch-1GiB-reusable-spill-floor",
        "spill_floor_bytes":1073741824u64,"actual_cuda_driver_version":driver_version,
        "model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"hardware":hardware,
        "allocated":allocated,"cleanup_complete":true,"same_request_case1":true,
        "cache_state":"no replayed helper; actual per-case before/after counters; same loaded owners but fresh target/draft each request",
        "GateC":false,"GateD":false,"performance_acceptance":false,"HTTP_endagent_speed_claim":false,"longcontext_170K":false}));
    assert!(parity, "case1 differs from retained actual Native IDs/text/Length/Usage");
    eprintln!("PUBLIC five cases completed allocated=0 case1_native_parity=true paired_original_pending=true");
}

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_retained_qk_qsa_owner() {
    assert_eq!(
        env::var("LELEKA_STRA169_RUN_PUBLIC_CANDIDATE_ONLY").as_deref(),
        Ok("yes")
    );
    let baseline = baseline();
    let hardware = metadata();
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(
        root.parent().unwrap().canonicalize().unwrap(),
        root.parent().unwrap()
    );
    std::fs::create_dir(&root).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    // Existing identical GDN recurrence was qualified in cdb5ec8a and current15b3.
    // Root runs only the new GDN full-products entry in this component cohort.
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    // Observation only. Missing/invalid inherited FD defers capture refusal;
    // the original later InheritedKarArchive gate remains authoritative.
    let observed_kar = std::fs::File::open(format!("/proc/self/fd/{fd}")).ok();
    let shard0_started = Instant::now();
    let (shard0, expert_capture) = Qwen4ExpArtifact::open_shard0_with_expert_capture(
        &path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0, observed_kar.as_ref(),
    ).expect("pinned shard0 failed");
    let shard0_digest_capture_ns = shard0_started.elapsed().as_nanos();
    drop(observed_kar);
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed");
    let m = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &m.model,
        &m.pre,
        m.tokens.clone(),
        m.merges.clone(),
        m.token_types.clone(),
    )
    .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    let (req, ids, canonical) = request(&tokenizer);
    assert_eq!(ids, baseline.input_ids);
    assert_eq!(ids.len(), 202);
    save(
        &root,
        "BASELINE-ADMISSION.json",
        &json!({"baseline_sha256":BASELINE_SHA,"retained_run":"24993ad2-9c7c-4a90-bfac-3e6e0b5685c1","retained_source_sha256":"ea8b6183c4f9bb5851054f908913d87b06c896c6408e8b737b97da77e3aba7e1","actual_baseline_phase":"warm","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_ids_match":true,"context_tokens":262144,"temperature_milli":0,"max_output_tokens":CAP,"historical_timing_used":false,"baseline_campaign_succeeded":false}),
    );
    save(&root, "PUBLIC-REQUEST.json", &canonical);
    save(
        &root,
        "FRAME.json",
        &json!({"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_prompt":req.prompt,"framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,"framed_count":ids.len(),"model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0}),
    );
    let inherited = InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited sealed KAR failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual KAR MTP binding failed");
    let mut profile_file = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000)
        .open(path("LELEKA_STRA169_EXPERT_PROFILE"))
        .expect("ROOT pinned STRP profile required");
    assert!(profile_file.metadata().unwrap().is_file());
    assert_eq!(profile_file.metadata().unwrap().len(), 196_632);
    let mut profile_bytes = Vec::new();
    profile_bytes
        .try_reserve_exact(196_632)
        .expect("bounded profile allocation failed");
    Read::by_ref(&mut profile_file)
        .take(196_633)
        .read_to_end(&mut profile_bytes)
        .unwrap();
    assert_eq!(profile_bytes.len(), 196_632);
    crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&profile_bytes)
        .expect("pure pinned profile admission failed before Driver");
    // Selected fresh binding only, before Driver/profile/session publication.
    let bank_started = Instant::now();
    let bank_admission = binding
        .adopt_resident_expert_capture(expert_capture)
        .expect("actual resident expert RAM bank admission failed");
    let bank_load_ns = bank_started.elapsed().as_nanos();
    let r = bank_admission;
    save(
        &root,
        "BANK-ADMISSION.json",
        &json!({"load_ns":bank_load_ns,"shard0_digest_capture_ns":shard0_digest_capture_ns,"source_transport":"same-fd-full-sha-opaque-capture","report":json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true})}),
    );
    // Reuse the already verified bound tokenizer; no long request or Native inference.
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = driver.version();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let output = OutputStage::load_compact(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    // Profile admission observes all eager Dense/QSA/router and MTP owners.
    let dense = DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention(&binding, context.as_ref()).unwrap();
    let preload_started = Instant::now();
    let mut moe = MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor(
        &binding,
        context.as_ref(),
        &profile_bytes,
    )
    .unwrap();
    let preload_ns = preload_started.elapsed().as_nanos();
    drop(profile_file);
    drop(profile_bytes);
    // Already qualified DirectDown/components are not replayed. Every case
    // gets a fresh target/draft; one genuine weight/cache owner load is shared.
    let candidate = catch_unwind(AssertUnwindSafe(|| {
        let mut inputs = Inputs {
            binding: &binding,
            output: &output,
            kar: &mut kar,
            moe: &mut moe,
            dense: &dense,
            tokenizer: &tokenizer,
            context: &context,
            eos,
            shared: Shared {
                ready: AtomicBool::new(true),
                shutdown: AtomicBool::new(false),
                active: Mutex::new(None),
            },
        };
        crate::qwen_forward::owner_wall_profile::arm()
            .expect("actual owner wall profile admission failed");
        let (case_manifest, case_manifest_sha) = inputs.prepare_five_public_frames();
        fivecase_runtime::run_on_loaded_with_policy(&mut inputs, &case_manifest, &case_manifest_sha, "integer-gr256-streamed-spill-retained-qk40960-qsa108544")

    }));
    let disabled = crate::qwen_forward::oracle_capture::disable(&output);
    let shared_tail_rows = moe.test_shared_tail_witness();
    let lru_witness = moe.test_lru_witness();
    let lru_metadata_bytes = moe.test_lru_metadata_bytes();
    let profile_witness = moe.test_profile_witness();
    let profile_json = profile_witness.as_ref().ok().map(|w| {
        json!({
            "profile_sha256":"8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            "complete_pinned_experts":w.prefix,"pinned_bytes":w.pinned_bytes,"spill_bytes":w.spill_bytes,
        "post_preload_source_read_bytes_including_shared":w.post_preload_read_bytes,
        "post_preload_upload_bytes_including_shared":w.post_preload_upload_bytes,
            "spill_reserve":w.spill_reserve,"largest_triplet":w.largest_triplet,
            "metadata_bytes":w.metadata_bytes,"main_slot_limit":w.main_slot_limit,
            "fixed_resident_upload_bytes_before_profile":w.fixed_resident_upload_bytes,"pinned_hits":w.pinned_hits,"spill_hits":w.spill_hits,
            "spill_misses":w.spill_misses,"preload_read_bytes":w.preload_read_bytes,
            "preload_upload_bytes":w.preload_upload_bytes,"preload_ns":preload_ns,
            "preload_in_generation_timing":false,"normal_defaults_changed":false
        })
    });
    let mtp_input_completions = moe.test_mtp_input_completions();
    let moe_closed = moe.close();
    let router_rows = dense.test_router_witness();
    let gr_batch_completions = dense.test_gr_batch_completions();
    let retained_scratch_witness = dense.test_retained_scratch_witness();
    let dense_closed = dense.close();
    drop(kar);
    let compact_head_completions = output.test_compact_completions();
    drop(output);
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(c) => Some(c.close()),
        Err(c) => {
            drop(c);
            None
        }
    };
    let bank_after = binding.resident_expert_source_report();
    drop(binding);
    drop(inherited);
    let owner_wall_profile = crate::qwen_forward::owner_wall_profile::drain();
    let cleanup_artifact = catch_unwind(AssertUnwindSafe(|| {
        let profile_rows = owner_wall_profile.as_ref().ok().map(|samples| {
            samples.iter().map(|sample| json!({
                "label":sample.label,"attempted_scope_count":sample.count,
                "inclusive_owner_wall_ns":sample.total_ns,"max_scope_ns":sample.max_ns
            })).collect::<Vec<_>>()
        });
        save(
            &root,
            "OWNER-WALL.json",
            &json!({"schema":1,"valid":owner_wall_profile.is_ok(),
                "error":owner_wall_profile.as_ref().err(),"rows":profile_rows,
                "metadata":hardware,"owner_output_directory":root,
                "cache_before":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"][0]["cache_before"].clone()),
                "cache_after":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"].as_array().unwrap().last().unwrap()["cache_after"].clone()),
                "scope":"six fixed producer categories during actual owner generation; excludes loading, preload and helper",
                "drained_after_all_attempted_teardown":true,
                "counts":"attempted mixed scalar/group/role/drain invocations, including errors; not products or tokens",
                "clock":"inclusive CPU owner wall with existing completion waits; not GPU service time",
                "nested_totals_not_additive":true,"complete_request_accounting":false,
                "overhead":"one Instant pair and bounded TLS accounting per armed invocation; diagnostic run has instrumentation overhead",
                "additional_cuda_calls":0,"additional_tensor_reads":0,
                "performance_acceptance":false}),
        );
        if let Ok(Some(r)) = bank_after {
            save(
                &root,
                "BANK-COPIES.json",
                &json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true}),
            );
        }
        save(
            &root,
            "CLEANUP.json",
            &json!({"oracle_disabled":disabled.is_ok(),"moe_closed":moe_closed.is_ok(),"dense_closed":dense_closed.is_ok(),"synchronized":synchronized.is_ok(),"allocated":allocated,"context_closed":matches!(&closed,Some(Ok(()))),"generation_succeeded":candidate.is_ok(),"actual_pinned_profile":profile_json,"actual_retained_scratch":retained_scratch_witness.as_ref().ok().map(|(bytes,rows)| json!({"bytes":bytes,"completed_qsa_rows":rows})),"actual_queued_shared_tail_rows":shared_tail_rows,"actual_mtp_input_completions":mtp_input_completions,"actual_compact_head_completions":compact_head_completions,"actual_gr_batch_inject_completions":gr_batch_completions,"actual_lru_index":{"victim_lookups":lru_witness.0,"metadata_updates":lru_witness.1,"removals":lru_witness.2,"metadata_bytes":lru_metadata_bytes.as_ref().ok().copied()},"actual_router_scratch_rows":router_rows.as_ref().ok(),"actual_router_scratch_reuses":router_rows.as_ref().ok().map(|rows| rows.saturating_sub(1))}),
        );
    }));
    let candidate = match candidate {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    if let Err(secondary) = cleanup_artifact {
        resume_unwind(secondary);
    }
    let five_json = candidate.json_after_teardown();
    save(&root, "FIVE-CASE.json", &five_json);
    assert!(disabled.is_ok() && moe_closed.is_ok() && dense_closed.is_ok() && synchronized.is_ok());
    assert_eq!(allocated, 0);
    assert!(matches!(closed, Some(Ok(()))));
    assert!(owner_wall_profile.is_ok(), "actual owner wall profile drain failed");
    assert!(
        profile_witness.is_ok_and(|w| w.prefix > 0
            && w.pinned_hits > 0
            && w.metadata_bytes <= 16 * 1024 * 1024),
        "actual bounded pinned profile owner/hit witness missing"
    );
    // Quality assertions follow every attempted teardown and preserve a primary
    // generation panic/error. There is no Native call or historical timing ratio.
    assert!(gr_batch_completions > 0, "actual retained GR batch injection did not complete");
    assert!(compact_head_completions > 0, "actual compact full-vocabulary head did not complete");
    assert!(mtp_input_completions > 0, "actual completed MTP input queue was not executed");
    assert!(
        shared_tail_rows > 0,
        "actual queued target shared tail was not executed"
    );
    assert!(
        router_rows.as_ref().is_ok_and(|rows| *rows > 1),
        "actual router scratch was not reused"
    );
    assert!(
        lru_witness.0 > 0 && lru_witness.1 > 0 && lru_witness.2 > 0,
        "actual indexed lookup/update/removal path was not exercised"
    );
    assert!(
        lru_metadata_bytes.is_ok_and(|bytes| bytes > 0 && bytes <= 16 * 1024 * 1024),
        "bounded actual index metadata charge missing"
    );
    assert!(retained_scratch_witness.is_ok_and(|(bytes, rows)| bytes == 149504 && rows > 1), "actual retained scratch owner rows absent");
    candidate.assert_after_teardown();
    let first = &five_json["cases"][0];
    assert_eq!(token_ids(&first["input_token_ids"]), baseline.input_ids);
    let parity = token_ids(&first["output_token_ids"]) == baseline.output_ids
        && first["text"].as_str() == Some(baseline.text.as_str())
        && first["finish_reason"] == json!("Length")
        && first["usage"] == json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0});
    save(&root, "QUALITY.json", &json!({"case1_retained_native_parity":parity,
        "quality_against_original17":null,"requires_matching_original_five":true,
        "changed_owner_policy":"digest-capture-queued-input-compact-head-GR-batch-1GiB-spill-retained-qk40960-qsa108544",
        "spill_floor_bytes":1073741824u64,"actual_cuda_driver_version":driver_version,
        "model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"hardware":hardware,
        "allocated":allocated,"cleanup_complete":true,"same_request_case1":true,
        "cache_state":"no replayed helper; actual per-case before/after counters; same loaded owners but fresh target/draft each request",
        "GateC":false,"GateD":false,"performance_acceptance":false,"HTTP_endagent_speed_claim":false,"longcontext_170K":false}));
    assert!(parity, "case1 differs from retained actual Native IDs/text/Length/Usage");
    eprintln!("PUBLIC five cases completed allocated=0 case1_native_parity=true paired_original_pending=true");
}

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_resident_owners() {
    assert_eq!(
        env::var("LELEKA_STRA169_RUN_PUBLIC_CANDIDATE_ONLY").as_deref(),
        Ok("yes")
    );
    let baseline = baseline();
    let hardware = metadata();
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(
        root.parent().unwrap().canonicalize().unwrap(),
        root.parent().unwrap()
    );
    std::fs::create_dir(&root).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    // Existing identical GDN recurrence was qualified in cdb5ec8a and current15b3.
    // Root runs only the new GDN full-products entry in this component cohort.
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    // Observation only. Missing/invalid inherited FD defers capture refusal;
    // the original later InheritedKarArchive gate remains authoritative.
    let observed_kar = std::fs::File::open(format!("/proc/self/fd/{fd}")).ok();
    let shard0_started = Instant::now();
    let (shard0, expert_capture) = Qwen4ExpArtifact::open_shard0_with_expert_capture_incremental(
        &path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0, observed_kar.as_ref(),
    ).expect("pinned shard0 failed");
    let shard0_digest_capture_ns = shard0_started.elapsed().as_nanos();
    drop(observed_kar);
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed");
    let m = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &m.model,
        &m.pre,
        m.tokens.clone(),
        m.merges.clone(),
        m.token_types.clone(),
    )
    .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    let (req, ids, canonical) = request(&tokenizer);
    assert_eq!(ids, baseline.input_ids);
    assert_eq!(ids.len(), 202);
    save(
        &root,
        "BASELINE-ADMISSION.json",
        &json!({"baseline_sha256":BASELINE_SHA,"retained_run":"24993ad2-9c7c-4a90-bfac-3e6e0b5685c1","retained_source_sha256":"ea8b6183c4f9bb5851054f908913d87b06c896c6408e8b737b97da77e3aba7e1","actual_baseline_phase":"warm","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_ids_match":true,"context_tokens":262144,"temperature_milli":0,"max_output_tokens":CAP,"historical_timing_used":false,"baseline_campaign_succeeded":false}),
    );
    save(&root, "PUBLIC-REQUEST.json", &canonical);
    save(
        &root,
        "FRAME.json",
        &json!({"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_prompt":req.prompt,"framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,"framed_count":ids.len(),"model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0}),
    );
    let inherited = InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited sealed KAR failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual KAR MTP binding failed");
    let mut profile_file = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000)
        .open(path("LELEKA_STRA169_EXPERT_PROFILE"))
        .expect("ROOT pinned STRP profile required");
    assert!(profile_file.metadata().unwrap().is_file());
    assert_eq!(profile_file.metadata().unwrap().len(), 196_632);
    let mut profile_bytes = Vec::new();
    profile_bytes
        .try_reserve_exact(196_632)
        .expect("bounded profile allocation failed");
    Read::by_ref(&mut profile_file)
        .take(196_633)
        .read_to_end(&mut profile_bytes)
        .unwrap();
    assert_eq!(profile_bytes.len(), 196_632);
    crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&profile_bytes)
        .expect("pure pinned profile admission failed before Driver");
    // Selected fresh binding only, before Driver/profile/session publication.
    let bank_started = Instant::now();
    let bank_admission = binding
        .adopt_resident_expert_capture(expert_capture)
        .expect("actual resident expert RAM bank admission failed");
    let bank_load_ns = bank_started.elapsed().as_nanos();
    let r = bank_admission;
    save(
        &root,
        "BANK-ADMISSION.json",
        &json!({"load_ns":bank_load_ns,"shard0_digest_capture_ns":shard0_digest_capture_ns,"source_transport":"same-fd-full-sha-opaque-capture","report":json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true})}),
    );
    // Reuse the already verified bound tokenizer; no long request or Native inference.
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = driver.version();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let output = OutputStage::load_compact(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    // Profile admission observes all eager Dense/QSA/router and MTP owners.
    let dense = DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(&binding, context.as_ref()).unwrap();
    let preload_started = Instant::now();
    let mut moe = MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor_shared_permanent_learned_main_lru(
        &binding,
        context.as_ref(),
        &profile_bytes,
    )
    .unwrap();
    let preload_ns = preload_started.elapsed().as_nanos();
    drop(profile_file);
    drop(profile_bytes);
    // Already qualified DirectDown/components are not replayed. Every case
    // gets a fresh target/draft; one genuine weight/cache owner load is shared.
    let candidate = catch_unwind(AssertUnwindSafe(|| {
        let mut inputs = Inputs {
            binding: &binding,
            output: &output,
            kar: &mut kar,
            moe: &mut moe,
            dense: &dense,
            tokenizer: &tokenizer,
            context: &context,
            eos,
            shared: Shared {
                ready: AtomicBool::new(true),
                shutdown: AtomicBool::new(false),
                active: Mutex::new(None),
            },
        };
        crate::qwen_forward::owner_wall_profile::arm()
            .expect("actual owner wall profile admission failed");
        let (case_manifest, case_manifest_sha) = inputs.prepare_five_public_frames();
        fivecase_runtime::run_on_loaded_with_policy(&mut inputs, &case_manifest, &case_manifest_sha, "integer-gr256-resident-owners-learned-main-shared192-gdn-journal-incremental-capture")

    }));
    let disabled = crate::qwen_forward::oracle_capture::disable(&output);
    let shared_tail_rows = moe.test_shared_tail_witness();
    let lru_witness = moe.test_lru_witness();
    let lru_metadata_bytes = moe.test_lru_metadata_bytes();
    let profile_witness = moe.learned_main_witness(&binding);
    let shared_witness = moe.shared_permanent_witness();
    let profile_json = profile_witness.as_ref().ok().map(|w| json!({
        "policy":"learned-main-lru-shared192", "routed_matrices":w.routed_matrices,
        "routed_bytes":w.routed_bytes,"shared_matrices":w.shared_matrices,"shared_bytes":w.shared_bytes,
        "main_bytes":w.main_bytes,"main_slot_limit":w.main_slot_limit,"metadata_bytes":w.metadata_bytes,
        "historical_prefix":w.historical_prefix,"historical_routed_preload_bytes":w.historical_routed_preload_bytes,
        "age":w.age,"preload_ns":preload_ns,"normal_defaults_changed":false,
        "shared_witness_valid":shared_witness.is_ok()
    }));
    let mtp_input_completions = moe.test_mtp_input_completions();
    let moe_closed = moe.close();
    let router_rows = dense.test_router_witness();
    let gr_batch_completions = dense.test_gr_batch_completions();
    let retained_scratch_witness = dense.test_retained_scratch_witness();
    let dense_closed = dense.close();
    drop(kar);
    let compact_head_completions = output.test_compact_completions();
    drop(output);
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(c) => Some(c.close()),
        Err(c) => {
            drop(c);
            None
        }
    };
    let bank_after = binding.resident_expert_source_report();
    drop(binding);
    drop(inherited);
    let owner_wall_profile = crate::qwen_forward::owner_wall_profile::drain();
    let cleanup_artifact = catch_unwind(AssertUnwindSafe(|| {
        let profile_rows = owner_wall_profile.as_ref().ok().map(|samples| {
            samples.iter().map(|sample| json!({
                "label":sample.label,"attempted_scope_count":sample.count,
                "inclusive_owner_wall_ns":sample.total_ns,"max_scope_ns":sample.max_ns
            })).collect::<Vec<_>>()
        });
        save(
            &root,
            "OWNER-WALL.json",
            &json!({"schema":1,"valid":owner_wall_profile.is_ok(),
                "error":owner_wall_profile.as_ref().err(),"rows":profile_rows,
                "metadata":hardware,"owner_output_directory":root,
                "cache_before":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"][0]["cache_before"].clone()),
                "cache_after":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"].as_array().unwrap().last().unwrap()["cache_after"].clone()),
                "scope":"six fixed producer categories during actual owner generation; excludes loading, preload and helper",
                "drained_after_all_attempted_teardown":true,
                "counts":"attempted mixed scalar/group/role/drain invocations, including errors; not products or tokens",
                "clock":"inclusive CPU owner wall with existing completion waits; not GPU service time",
                "nested_totals_not_additive":true,"complete_request_accounting":false,
                "overhead":"one Instant pair and bounded TLS accounting per armed invocation; diagnostic run has instrumentation overhead",
                "additional_cuda_calls":0,"additional_tensor_reads":0,
                "performance_acceptance":false}),
        );
        if let Ok(Some(r)) = bank_after {
            save(
                &root,
                "BANK-COPIES.json",
                &json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true}),
            );
        }
        save(
            &root,
            "CLEANUP.json",
            &json!({"oracle_disabled":disabled.is_ok(),"moe_closed":moe_closed.is_ok(),"dense_closed":dense_closed.is_ok(),"synchronized":synchronized.is_ok(),"allocated":allocated,"context_closed":matches!(&closed,Some(Ok(()))),"generation_succeeded":candidate.is_ok(),"actual_pinned_profile":profile_json,"actual_retained_scratch":retained_scratch_witness.as_ref().ok().map(|(bytes,rows)| json!({"bytes":bytes,"completed_qsa_rows":rows})),"actual_queued_shared_tail_rows":shared_tail_rows,"actual_mtp_input_completions":mtp_input_completions,"actual_compact_head_completions":compact_head_completions,"actual_gr_batch_inject_completions":gr_batch_completions,"actual_lru_index":{"victim_lookups":lru_witness.0,"metadata_updates":lru_witness.1,"removals":lru_witness.2,"metadata_bytes":lru_metadata_bytes.as_ref().ok().copied()},"actual_router_scratch_rows":router_rows.as_ref().ok(),"actual_router_scratch_reuses":router_rows.as_ref().ok().map(|rows| rows.saturating_sub(1))}),
        );
    }));
    let candidate = match candidate {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    if let Err(secondary) = cleanup_artifact {
        resume_unwind(secondary);
    }
    let five_json = candidate.json_after_teardown();
    save(&root, "FIVE-CASE.json", &five_json);
    assert!(disabled.is_ok() && moe_closed.is_ok() && dense_closed.is_ok() && synchronized.is_ok());
    assert_eq!(allocated, 0);
    assert!(matches!(closed, Some(Ok(()))));
    assert!(owner_wall_profile.is_ok(), "actual owner wall profile drain failed");
    assert!(profile_witness.is_ok_and(|w| w.routed_matrices > 0 && w.shared_matrices == 192
        && w.metadata_bytes <= 16 * 1024 * 1024), "actual learned main owner witness missing");
    assert!(shared_witness.is_ok(), "actual shared owner role witness missing");
    // Quality assertions follow every attempted teardown and preserve a primary
    // generation panic/error. There is no Native call or historical timing ratio.
    assert!(gr_batch_completions > 0, "actual retained GR batch injection did not complete");
    assert!(compact_head_completions > 0, "actual compact full-vocabulary head did not complete");
    assert!(mtp_input_completions > 0, "actual completed MTP input queue was not executed");
    assert!(
        shared_tail_rows > 0,
        "actual queued target shared tail was not executed"
    );
    assert!(
        router_rows.as_ref().is_ok_and(|rows| *rows > 1),
        "actual router scratch was not reused"
    );
    assert!(
        lru_witness.0 > 0 && lru_witness.1 > 0 && lru_witness.2 > 0,
        "actual indexed lookup/update/removal path was not exercised"
    );
    assert!(
        lru_metadata_bytes.is_ok_and(|bytes| bytes > 0 && bytes <= 16 * 1024 * 1024),
        "bounded actual index metadata charge missing"
    );
    assert!(retained_scratch_witness.is_ok_and(|(bytes, rows)| bytes == 149504 && rows > 1), "actual retained scratch owner rows absent");
    candidate.assert_after_teardown();
    let first = &five_json["cases"][0];
    assert_eq!(token_ids(&first["input_token_ids"]), baseline.input_ids);
    let parity = token_ids(&first["output_token_ids"]) == baseline.output_ids
        && first["text"].as_str() == Some(baseline.text.as_str())
        && first["finish_reason"] == json!("Length")
        && first["usage"] == json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0});
    save(&root, "QUALITY.json", &json!({"case1_retained_native_parity":parity,
        "quality_against_original17":null,"requires_matching_original_five":true,
        "changed_owner_policy":"incremental-capture-learned-main-shared192-gdn-journal-qk40960-qsa108544",
        "spill_floor_bytes":1073741824u64,"actual_cuda_driver_version":driver_version,
        "model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"hardware":hardware,
        "allocated":allocated,"cleanup_complete":true,"same_request_case1":true,
        "cache_state":"no replayed helper; actual per-case before/after counters; same loaded owners but fresh target/draft each request",
        "GateC":false,"GateD":false,"performance_acceptance":false,"HTTP_endagent_speed_claim":false,"longcontext_170K":false}));
    assert!(parity, "case1 differs from retained actual Native IDs/text/Length/Usage");
    eprintln!("PUBLIC five cases completed allocated=0 case1_native_parity=true paired_original_pending=true");
}

#[path = "native_down_adaptive_candidate_only.rs"]
mod adaptive_slots;
