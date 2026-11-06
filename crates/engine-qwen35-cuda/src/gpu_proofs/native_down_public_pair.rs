//! One-load private PUBLIC generation pair; actual owner timings, never HTTP timings.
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
#[path = "long_public_preflight/long_public_request.rs"]
mod long_public_preflight;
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
}
impl Arm {
    fn json(&self, phase: &str, policy: &str) -> Value {
        let windows: Vec<_> = self.measurement.windows.iter().map(|w| json!({"draft_steps":w.draft_steps,"verified_ids":w.verified_ids,"verified_count":w.verified_count,"authoritative_eos":w.authoritative_eos,"accepted_non_eos_drafts":w.accepted_non_eos_drafts})).collect();
        json!({"phase":phase,"execution_policy":policy,"input_token_ids":self.measurement.input_token_ids,"output_token_ids":self.measurement.output_token_ids,"retained_prefix_tokens":self.measurement.retained_prefix_tokens,"prefill_ns":u64::try_from(self.measurement.prefill.as_nanos()).unwrap(),"decode_ns":u64::try_from(self.measurement.decode.as_nanos()).unwrap(),"windows":windows,"cache_before":cache_json(self.measurement.cache_before),"cache_after":cache_json(self.measurement.cache_after),"completed":self.measurement.completed,"stopped":self.measurement.stopped,"terminal_published":self.measurement.terminal_published,"text":self.text,"usage":{"input_tokens":self.usage.input_tokens,"output_tokens":self.usage.output_tokens,"reused_input_tokens":self.usage.reused_input_tokens},"finish_reason":format!("{:?}",self.reason)})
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
            while let Some(event) = stream.recv().expect("pair stream missing terminal") {
                match event {
                    GenerationEvent::TextDelta { text: delta } => {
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
            (text, usage, terminal)
        });
        let before = cache(self.moe.counters(), self.dense.counters());
        let recorder =
            std::cell::RefCell::new(measurement::Recorder::new(ids, req.max_output_tokens));
        let mut pending = None;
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
                let (text, seen_usage, seen_terminal) = joined.unwrap_or_default();
                let progress = recorder.borrow();
                let (output_ids, window_count, prefill_completed) = progress.diagnostic_progress();
                save(
                    &path("LELEKA_STRA169_PAIR_OUTPUT"),
                    "GENERATION-FAILURE.json",
                    &json!({"terminal":diagnostic,"terminal_published":published,"terminal_seen_matches":seen_terminal.as_ref()==Some(&terminal),"consumer_failed":consumer_failed,"usage_seen":seen_usage.map(|u|json!({"input_tokens":u.input_tokens,"output_tokens":u.output_tokens,"reused_input_tokens":u.reused_input_tokens})),"public_text":text,"text_bytes":text.len(),"actual_observed_output_ids":output_ids,"window_count":window_count,"prefill_completed":prefill_completed,"phase":phase,"allocated_at_failure":self.context.allocated_bytes(),"device_budget_bytes":self.context.budget_bytes(),"is_native_control":execution==EvaluationExecution::Native}),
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
        let (text, seen_usage, seen_terminal) = drain.join().expect("actual pair consumer failed");
        assert!(published && seen_terminal.as_ref() == Some(&terminal));
        assert!(seen_usage.as_ref() == Some(&usage));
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
#[test]
#[ignore = "ROOT one-load public paired owner generation; no serving overlap"]
fn pinned_single_load_public_native_vs_native_down_outer256_pair() {
    assert_eq!(
        env::var("LELEKA_STRA169_RUN_PUBLIC_NATIVE_DOWN_PAIR").as_deref(),
        Ok("yes")
    );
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
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    let shard0 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 failed");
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
    save(&root, "PUBLIC-REQUEST.json", &canonical);
    save(
        &root,
        "FRAME.json",
        &json!({"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_prompt":req.prompt,"framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,"framed_count":ids.len(),"model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0}),
    );
    let inherited = InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited sealed KAR failed");
    let binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual KAR MTP binding failed");
    // Actual shard-bound tokenizer was constructed before artifact moved into
    // successful binding. No asset reopening or second whole-model hash scan.
    let remaining = ARTIFACT_CAP
        .checked_sub(ARTIFACT_BYTES.load(Ordering::Acquire))
        .expect("public pair budget accounting invalid");
    let (_, long_bytes) = long_public_preflight::produce_on_bound_tokenizer(
        &tokenizer,
        MODEL_DIGEST,
        &root.join("long-preflight"),
        remaining,
        reserve_artifacts,
    )
    .expect("actual public long preflight refused before CUDA initialization");
    eprintln!(
        "PUBLIC long preflight serialized_bytes={long_bytes}; whole package cap={ARTIFACT_CAP}"
    );
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = driver.version();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let output = OutputStage::load(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    let mut moe =
        MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv(&binding, context.as_ref())
            .unwrap();
    let dense = DenseWeightCache::new(&binding, context.as_ref()).unwrap();
    let pair = catch_unwind(AssertUnwindSafe(|| {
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
        // Warm exact PUBLIC traffic once per policy; fresh numeric state every
        // arm. Actual misses/uploads are still recorded, never called fully hot.
        let warm_a = inputs.arm(&req, &ids, EvaluationExecution::Native, "warm-native64");
        save(
            &root,
            "WARM-NATIVE64.json",
            &warm_a.json("warm", "native64-same-dual-cache-retained-mtp-kv"),
        );
        let warm_b = inputs.arm(
            &req,
            &ids,
            EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            "warm-nativeDown-retainedGR256",
        );
        save(
            &root,
            "WARM-NATIVE-DOWN256.json",
            &warm_b.json(
                "warm",
                "integer-gu-native-down-retained-gr256-retained-mtp-kv",
            ),
        );
        let a = inputs.arm(&req, &ids, EvaluationExecution::Native, "measured-native64");
        save(
            &root,
            "MEASURED-NATIVE64.json",
            &a.json("measured", "native64-same-dual-cache-retained-mtp-kv"),
        );
        let b = inputs.arm(
            &req,
            &ids,
            EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            "measured-nativeDown-retainedGR256",
        );
        save(
            &root,
            "MEASURED-NATIVE-DOWN256.json",
            &b.json(
                "measured",
                "integer-gu-native-down-retained-gr256-retained-mtp-kv",
            ),
        );
        (warm_a, warm_b, a, b)
    }));
    let disabled = crate::qwen_forward::oracle_capture::disable(&output);
    let moe_closed = moe.close();
    let dense_closed = dense.close();
    drop(kar);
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
    drop(binding);
    drop(inherited);
    save(
        &root,
        "CLEANUP.json",
        &json!({"oracle_disabled":disabled.is_ok(),"moe_closed":moe_closed.is_ok(),"dense_closed":dense_closed.is_ok(),"synchronized":synchronized.is_ok(),"allocated":allocated,"context_closed":matches!(&closed,Some(Ok(()))),"generation_succeeded":pair.is_ok()}),
    );
    let (warm_a, warm_b, a, b) = match pair {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    assert!(disabled.is_ok() && moe_closed.is_ok() && dense_closed.is_ok() && synchronized.is_ok());
    assert_eq!(allocated, 0);
    assert!(matches!(closed, Some(Ok(()))));
    let records = json!([
        warm_a.json("warm", "native64-same-dual-cache-retained-mtp-kv"),
        warm_b.json("warm", "integer-gu-native-down-retained-gr256-retained-mtp-kv"),
        a.json("measured", "native64-same-dual-cache-retained-mtp-kv"),
        b.json("measured", "integer-gu-native-down-retained-gr256-retained-mtp-kv")
    ]);
    save(&root, "OWNER-MEASUREMENTS.json", &records);
    let parity = warm_a.measurement.output_token_ids == a.measurement.output_token_ids
        && warm_b.measurement.output_token_ids == b.measurement.output_token_ids
        && warm_a.text == a.text
        && warm_b.text == b.text
        && warm_a.reason == a.reason
        && warm_b.reason == b.reason
        && warm_a.usage == a.usage
        && warm_b.usage == b.usage
        && a.measurement.output_token_ids == b.measurement.output_token_ids
        && a.text == b.text
        && a.reason == b.reason
        && a.usage == b.usage;
    let mtp = a.offered() > 0 && b.offered() > 0;
    save(
        &root,
        "PAIR.json",
        &json!({"scope":"actual public framed owner prefill/decode; excludes HTTP/daemon/tool-task and model load","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"device_budget_bytes":DEVICE_BUDGET,"context_tokens":262144,"hardware":hardware,"actual_cuda_driver_version":driver_version,"framed_tokens":ids.len(),"output_cap":CAP,"measured_order":["Native64","IntegerGU-nativeDown-retainedGR256"],"cache_state":"same loaded model/shared actual native-integer dual weight owner, retained MTP KV ring and counters; real MMQ transient reservation before packets; prewarmed PUBLIC request once each; fresh numeric target+draft each arm; not assumed all expert hits","greedy_output_ids_equal":parity,"actual_mtp_offered":{"baseline":a.offered(),"candidate":b.offered()},"actual_mtp_exercised":mtp,"natural_early_eos_or_no_draft_scope":!mtp,"baseline_prefill_ns":u64::try_from(a.measurement.prefill.as_nanos()).unwrap(),"candidate_prefill_ns":u64::try_from(b.measurement.prefill.as_nanos()).unwrap(),"baseline_decode_ns":u64::try_from(a.measurement.decode.as_nanos()).unwrap(),"candidate_decode_ns":u64::try_from(b.measurement.decode.as_nanos()).unwrap(),"single_descriptive_pair":true,"owner_prefill_ratio_if_equal_work":if parity && !b.measurement.prefill.is_zero() {Some(a.measurement.prefill.as_secs_f64()/b.measurement.prefill.as_secs_f64())}else{None},"owner_decode_ratio_if_equal_work":if parity && !b.measurement.decode.is_zero() {Some(a.measurement.decode.as_secs_f64()/b.measurement.decode.as_secs_f64())}else{None},"same_actual_device_context":true,"retained_mtp_kv_factory":true,"mmq_transient_reservation":true,"GateC":false,"GateD":false,"HTTP_endagent_speed_claim":false,"longcontext_170K":false,"allocated":0,"cleanup_complete":true}),
    );
    assert!(
        parity,
        "actual PUBLIC output token/text/finish/Usage parity failed; no equal-work speed claim"
    );
    eprintln!(
        "PUBLIC native64/nativeDown-retainedGR256 owner pair recorded framed={} output={} actual_mtp={} allocated=0 GateC=false GateD=false HTTP=false longcontext=false",
        ids.len(),
        a.measurement.output_token_ids.len(),
        mtp
    );
}
