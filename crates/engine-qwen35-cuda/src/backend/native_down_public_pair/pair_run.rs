//! The one-load PUBLIC pair: sealed inputs, one owner load, four arms (two warm, two measured) and the artifacts.
use super::{
    ARTIFACT_BYTES, ARTIFACT_CAP, Arm, AssertUnwindSafe, AtomicBool, CAP, DEVICE_BUDGET, Driver, Duration,
    EvaluationExecution, GenerationRequest, InheritedKarArchive, Inputs, KAR_MTP_PROFILE, MODEL_DIGEST, ModelBinding,
    Mutex, Ordering, PathBuf, Qwen4ExpArtifact, Rc, SHARD0, SHARD1, Shared, Tokenizer, Value, VerifiedGgufFile,
    catch_unwind, env, json, long_public_preflight, merged, metadata, ns, path, request, reserve_artifacts,
    resume_unwind, save, sha,
};
#[cfg(feature = "preview-path")]
use super::{DenseWeightCache, KarPleCache, MoeWeightCache, OutputStage};
use std::os::unix::fs::PermissionsExt;

const NATIVE_POLICY: &str = "native64-same-dual-cache-retained-mtp-kv";
const DOWN_POLICY: &str = "integer-gu-native-down-retained-gr256-retained-mtp-kv";
const CACHE_STATE: &str = "same loaded model/shared actual native-integer dual weight owner, retained MTP KV ring \
    and counters; real MMQ transient reservation before packets; prewarmed PUBLIC request once each; fresh numeric \
    target+draft each arm; not assumed all expert hits";
/// The phases, files and label of the two arms of one round.
struct Round {
    label: &'static str,
    native_phase: &'static str,
    down_phase: &'static str,
    native_file: &'static str,
    down_file: &'static str,
}
const WARM: Round = Round {
    label: "warm",
    native_phase: "warm-native64",
    down_phase: "warm-nativeDown-retainedGR256",
    native_file: "WARM-NATIVE64.json",
    down_file: "WARM-NATIVE-DOWN256.json",
};
const MEASURED: Round = Round {
    label: "measured",
    native_phase: "measured-native64",
    down_phase: "measured-nativeDown-retainedGR256",
    native_file: "MEASURED-NATIVE64.json",
    down_file: "MEASURED-NATIVE-DOWN256.json",
};
/// The sealed request: its framed prompt and token ids.
struct Case {
    req: GenerationRequest,
    ids: Vec<u32>,
}
/// The four arms: warm and measured, Native64 and the candidate.
struct Pair {
    warm_a: Arm,
    warm_b: Arm,
    a: Arm,
    b: Arm,
}

fn prepare_root() -> PathBuf {
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(root.parent().unwrap().canonicalize().unwrap(), root.parent().unwrap());
    std::fs::create_dir(&root).unwrap();
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    root
}
fn inherited_fd() -> u32 {
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    fd
}
fn open_artifact() -> Qwen4ExpArtifact {
    let shard0 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0).expect("pinned shard0 failed");
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).expect("pinned shard1 failed");
    Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed")
}
fn pinned_tokenizer(artifact: &Qwen4ExpArtifact) -> (Tokenizer, u32) {
    let m = artifact.tokenizer();
    let tokenizer =
        Tokenizer::from_vocabulary(&m.model, &m.pre, m.tokens.clone(), m.merges.clone(), m.token_types.clone())
            .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    (tokenizer, eos)
}
fn frame_json(case: &Case) -> Value {
    json!({"renderer_source_sha256":sha(include_bytes!("../../../../gateway-text/src/prompt.rs")),
        "framed_prompt":case.req.prompt,"framed_prompt_sha256":sha(case.req.prompt.as_bytes()),
        "input_token_ids":case.ids,"framed_count":case.ids.len(),"model_digest":MODEL_DIGEST,
        "max_output_tokens":CAP,"temperature_milli":0})
}
fn admit_request(root: &std::path::Path, tokenizer: &Tokenizer) -> Case {
    let (req, ids, canonical) = request(tokenizer);
    let case = Case { req, ids };
    save(root, "PUBLIC-REQUEST.json", &canonical);
    save(root, "FRAME.json", &frame_json(&case));
    case
}
fn bind_model(fd: u32, artifact: Qwen4ExpArtifact) -> (InheritedKarArchive, ModelBinding) {
    let inherited =
        InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE")).expect("inherited sealed KAR failed");
    let binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
        &leleka_model_format::verify_stamp::VerifyPolicy::default(),
    )
    .expect("actual KAR MTP binding failed");
    (inherited, binding)
}
fn long_preflight(root: &std::path::Path, tokenizer: &Tokenizer) {
    // Actual shard-bound tokenizer was constructed before artifact moved into
    // successful binding. No asset reopening or second whole-model hash scan.
    let remaining = ARTIFACT_CAP
        .checked_sub(ARTIFACT_BYTES.load(Ordering::Acquire))
        .expect("public pair budget accounting invalid");
    let (_, long_bytes) = long_public_preflight::produce_on_bound_tokenizer(
        tokenizer,
        MODEL_DIGEST,
        &root.join("long-preflight"),
        remaining,
        reserve_artifacts,
    )
    .expect("actual public long preflight refused before CUDA initialization");
    eprintln!("PUBLIC long preflight serialized_bytes={long_bytes}; whole package cap={ARTIFACT_CAP}");
}
/// Warm exact PUBLIC traffic once per policy; fresh numeric state every
/// arm. Actual misses/uploads are still recorded, never called fully hot.
fn round(inputs: &mut Inputs<'_, '_, '_>, root: &std::path::Path, case: &Case, round: &Round) -> (Arm, Arm) {
    let native = inputs.arm(&case.req, &case.ids, EvaluationExecution::Native, round.native_phase);
    save(root, round.native_file, &native.json(round.label, NATIVE_POLICY));
    let down = EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr;
    let candidate = inputs.arm(&case.req, &case.ids, down, round.down_phase);
    save(root, round.down_file, &candidate.json(round.label, DOWN_POLICY));
    (native, candidate)
}
fn same_output(x: &Arm, y: &Arm) -> bool {
    x.measurement.output_token_ids == y.measurement.output_token_ids
        && x.text == y.text
        && x.reason == y.reason
        && x.usage == y.usage
}
fn ratio(parity: bool, numerator: Duration, denominator: Duration) -> Option<f64> {
    if parity && !denominator.is_zero() { Some(numerator.as_secs_f64() / denominator.as_secs_f64()) } else { None }
}
fn pair_head_json(hardware: &Value, driver_version: &Value, framed_tokens: usize) -> Value {
    json!({"scope":"actual public framed owner prefill/decode; excludes HTTP/daemon/tool-task and model load",
        "model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"device_budget_bytes":DEVICE_BUDGET,
        "context_tokens":262144,"hardware":hardware,"actual_cuda_driver_version":driver_version,
        "framed_tokens":framed_tokens,"output_cap":CAP,
        "measured_order":["Native64","IntegerGU-nativeDown-retainedGR256"],"cache_state":CACHE_STATE})
}
fn pair_timing_json(p: &Pair, parity: bool, mtp: bool) -> Value {
    let (a, b) = (&p.a.measurement, &p.b.measurement);
    json!({"greedy_output_ids_equal":parity,
        "actual_mtp_offered":{"baseline":p.a.offered(),"candidate":p.b.offered()},
        "actual_mtp_exercised":mtp,"natural_early_eos_or_no_draft_scope":!mtp,
        "baseline_prefill_ns":ns(a.prefill),"candidate_prefill_ns":ns(b.prefill),
        "baseline_decode_ns":ns(a.decode),"candidate_decode_ns":ns(b.decode),"single_descriptive_pair":true,
        "owner_prefill_ratio_if_equal_work":ratio(parity, a.prefill, b.prefill),
        "owner_decode_ratio_if_equal_work":ratio(parity, a.decode, b.decode)})
}
fn pair_flags_json() -> Value {
    json!({"same_actual_device_context":true,"retained_mtp_kv_factory":true,"mmq_transient_reservation":true,
        "GateC":false,"GateD":false,"HTTP_endagent_speed_claim":false,"longcontext_170K":false,"allocated":0,
        "cleanup_complete":true})
}
/// The loaded caches and output head of the one admitted owner.
struct Owner<'ctx, 'driver> {
    output: OutputStage<'ctx, 'driver>,
    kar: KarPleCache<'ctx>,
    moe: MoeWeightCache<'ctx>,
    dense: DenseWeightCache<'ctx>,
}
/// How the owner and its Context closed.
struct Closed {
    oracle_disabled: bool,
    moe_closed: bool,
    dense_closed: bool,
    synchronized: bool,
    allocated: usize,
    context_closed: bool,
}
impl<'ctx, 'driver> Owner<'ctx, 'driver> {
    fn load(binding: &ModelBinding, context: &'ctx leleka_cuda_driver::Context<'driver>) -> Self {
        let output = OutputStage::load(binding, context).unwrap();
        let kar = KarPleCache::new(context, binding.kar_ple_binding().unwrap()).unwrap();
        let moe = MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv(binding, context).unwrap();
        let dense = DenseWeightCache::new(binding, context).unwrap();
        Owner { output, kar, moe, dense }
    }
    fn measure(&mut self, run: &RunCtx<'_, 'ctx>, root: &std::path::Path) -> Pair {
        let mut inputs = Inputs {
            binding: run.binding,
            output: &self.output,
            kar: &mut self.kar,
            moe: &mut self.moe,
            dense: &self.dense,
            tokenizer: run.tokenizer,
            context: run.context,
            eos: run.eos,
            shared: Shared {
                ready: AtomicBool::new(true),
                shutdown: AtomicBool::new(false),
                active: Mutex::new(None),
                activity: crate::backend::platform_activity(),
            },
        };
        let (warm_a, warm_b) = round(&mut inputs, root, run.case, &WARM);
        let (a, b) = round(&mut inputs, root, run.case, &MEASURED);
        Pair { warm_a, warm_b, a, b }
    }
    fn close(self) -> (bool, bool, bool) {
        let oracle_disabled = crate::qwen_forward::oracle_capture::disable(&self.output).is_ok();
        let moe_closed = self.moe.close().is_ok();
        let dense_closed = self.dense.close().is_ok();
        drop(self.kar);
        drop(self.output);
        (oracle_disabled, moe_closed, dense_closed)
    }
}
/// Borrowed state the arms need besides the loaded owner.
struct RunCtx<'a, 'ctx> {
    binding: &'a ModelBinding,
    tokenizer: &'a Tokenizer,
    context: &'a Rc<leleka_cuda_driver::Context<'ctx>>,
    eos: u32,
    case: &'a Case,
}
fn close_context(context: Rc<leleka_cuda_driver::Context<'_>>, owner: (bool, bool, bool)) -> Closed {
    let synchronized = context.synchronize().is_ok();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(c) => Some(c.close()),
        Err(c) => {
            drop(c);
            None
        }
    };
    let context_closed = matches!(&closed, Some(Ok(())));
    Closed {
        oracle_disabled: owner.0,
        moe_closed: owner.1,
        dense_closed: owner.2,
        synchronized,
        allocated,
        context_closed,
    }
}
fn save_cleanup(root: &std::path::Path, closed: &Closed, generation_succeeded: bool) {
    save(
        root,
        "CLEANUP.json",
        &json!({"oracle_disabled":closed.oracle_disabled,"moe_closed":closed.moe_closed,
            "dense_closed":closed.dense_closed,"synchronized":closed.synchronized,"allocated":closed.allocated,
            "context_closed":closed.context_closed,"generation_succeeded":generation_succeeded}),
    );
}
fn assert_closed(c: &Closed) {
    assert!(c.oracle_disabled && c.moe_closed && c.dense_closed && c.synchronized);
    assert_eq!(c.allocated, 0);
    assert!(c.context_closed);
}
fn conclude(root: &std::path::Path, p: &Pair, hardware: &Value, driver_version: &Value, framed: usize) {
    let records = json!([
        p.warm_a.json("warm", NATIVE_POLICY),
        p.warm_b.json("warm", DOWN_POLICY),
        p.a.json("measured", NATIVE_POLICY),
        p.b.json("measured", DOWN_POLICY)
    ]);
    save(root, "OWNER-MEASUREMENTS.json", &records);
    let parity = same_output(&p.warm_a, &p.a) && same_output(&p.warm_b, &p.b) && same_output(&p.a, &p.b);
    let mtp = p.a.offered() > 0 && p.b.offered() > 0;
    let pair = merged(pair_head_json(hardware, driver_version, framed), pair_timing_json(p, parity, mtp));
    save(root, "PAIR.json", &merged(pair, pair_flags_json()));
    assert!(parity, "actual PUBLIC output token/text/finish/Usage parity failed; no equal-work speed claim");
    eprintln!(
        "PUBLIC native64/nativeDown-retainedGR256 owner pair recorded framed={framed} output={} actual_mtp={mtp} \
         allocated=0 GateC=false GateD=false HTTP=false longcontext=false",
        p.a.measurement.output_token_ids.len()
    );
}
pub(super) fn run() {
    assert_eq!(env::var("LELEKA_STRA169_RUN_PUBLIC_NATIVE_DOWN_PAIR").as_deref(), Ok("yes"));
    let hardware = metadata();
    let root = prepare_root();
    let fd = inherited_fd();
    let artifact = open_artifact();
    let (tokenizer, eos) = pinned_tokenizer(&artifact);
    let case = admit_request(&root, &tokenizer);
    let (inherited, binding) = bind_model(fd, artifact);
    long_preflight(&root, &tokenizer);
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = json!(driver.version());
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let mut owner = Owner::load(&binding, context.as_ref());
    let run = RunCtx { binding: &binding, tokenizer: &tokenizer, context: &context, eos, case: &case };
    let pair = catch_unwind(AssertUnwindSafe(|| owner.measure(&run, &root)));
    let owner_closed = owner.close();
    let closed = close_context(context, owner_closed);
    drop(binding);
    drop(inherited);
    save_cleanup(&root, &closed, pair.is_ok());
    let pair = match pair {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    assert_closed(&closed);
    conclude(&root, &pair, &hardware, &driver_version, case.ids.len());
}
