//! Configured five PUBLIC cases on one actual Strata adaptive cache owner.
//! No Native inference replay; original paired quality/timing remains separately required.
use super::super::combined_changed_boundary_proof::rig::close_context_flags;
use super::{
    Arc, AssertUnwindSafe, AtomicBool, AtomicU64, BACKEND_API_VERSION, BASELINE_SHA, Backend, BackendCapabilities,
    BackendError, BackendIdentity, Baseline, CAP, CacheCounts, Clock, ContractError, DEVICE_BUDGET, DeferredTail,
    Digest, Driver, Duration, ErrorCode, EvaluationMeasurement, EvaluationObserver, ExperimentalConfig, ExpertSource,
    FinishReason, GenerationEvent, GenerationRequest, GenerationSink, GenerationStream, GenerationTerminal,
    InferenceMode, InheritedKarArchive, InputBindingError, Inputs, KAR_MTP_PROFILE, KarArchiveRef, KarExpertLevels,
    KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel, MODEL_DIGEST, MeasurementFailure,
    ModelBinding, ModelDescriptor, Mutex, OpenOptions, OpenOptionsExt, Ordering, OriginalServeChoice,
    OriginalServeMode, OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, Proof, Qwen4ExpArtifact,
    Qwen35Cuda, Qwen35CudaStart, Rc, Read, Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, Sha256, Shared,
    SupportedModelTuple, SyncSender, SystemClock, Tokenizer, Usage, Value, VerifiedGgufFile, WindowWitness, Write,
    baseline, catch_unwind, env, error, fivecase_runtime, json, metadata, path, request, resume_unwind, save, sha,
    thread, token_ids,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};
use leleka_model_format::qwen4exp::{ProvisionalExpertSource, ResidentExpertSourceReport};
use std::path::Path;

mod observe;
use observe::*;
mod cleanup;
use cleanup::*;

const POLICY: &str = "strata-adaptive-4-96-native-resident-CPU-miss-event-shared192-gdn-journal-incremental-capture";

/// The output directory: fresh, owner-only, under a canonical parent.
fn fresh_output_root() -> PathBuf {
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(root.parent().unwrap().canonicalize().unwrap(), root.parent().unwrap());
    std::fs::create_dir(&root).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    root
}

/// The public request, framed and checked against the retained Native baseline, with its admission documents.
fn save_public_admission(root: &Path, baseline: &Baseline, tokenizer: &Tokenizer) {
    let (req, ids, canonical) = request(tokenizer);
    assert_eq!(ids, baseline.input_ids);
    assert_eq!(ids.len(), 202);
    let renderer = sha(include_bytes!("../../../../gateway-text/src/prompt.rs"));
    save(
        root,
        "BASELINE-ADMISSION.json",
        &json!({
            "baseline_sha256":BASELINE_SHA,"retained_run":"24993ad2-9c7c-4a90-bfac-3e6e0b5685c1",
            "retained_source_sha256":"ea8b6183c4f9bb5851054f908913d87b06c896c6408e8b737b97da77e3aba7e1",
            "actual_baseline_phase":"warm","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,
            "renderer_source_sha256":renderer,"framed_ids_match":true,"context_tokens":262144,
            "temperature_milli":0,"max_output_tokens":CAP,"historical_timing_used":false,
            "baseline_campaign_succeeded":false
        }),
    );
    save(root, "PUBLIC-REQUEST.json", &canonical);
    save(
        root,
        "FRAME.json",
        &json!({
            "renderer_source_sha256":renderer,"framed_prompt":req.prompt,
            "framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,"framed_count":ids.len(),
            "model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0
        }),
    );
}

fn kar_descriptor() -> u32 {
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    fd
}

/// The bound model, its tokenizer and the one shard 0 expert capture still to be adopted.
struct Bound {
    binding: ModelBinding,
    inherited: InheritedKarArchive,
    tokenizer: Tokenizer,
    eos: u32,
    capture: ProvisionalExpertSource,
    capture_ns: u128,
}

/// The shard 0 expert capture, taken while the inherited archive is observed (observation only). Returns
/// the verified shard 0, the capture and the nanoseconds the capture took.
fn capture_shard0(fd: u32) -> (VerifiedGgufFile, ProvisionalExpertSource, u128) {
    // Observation only. Missing/invalid inherited FD defers capture refusal;
    // the original later InheritedKarArchive gate remains authoritative.
    let observed_kar = std::fs::File::open(format!("/proc/self/fd/{fd}")).ok();
    let shard0_started = Instant::now();
    let (shard0, capture) = Qwen4ExpArtifact::open_shard0_with_expert_capture_incremental(
        &path("LELEKA_STRA169_IQ3S_SHARD0"),
        SHARD0,
        observed_kar.as_ref(),
    )
    .expect("pinned shard0 failed");
    let capture_ns = shard0_started.elapsed().as_nanos();
    drop(observed_kar);
    (shard0, capture, capture_ns)
}

/// The artifact bound over both shards, with the tokenizer of its metadata and the EOS ID.
fn pinned_artifact(shard0: VerifiedGgufFile) -> (Qwen4ExpArtifact, Tokenizer, u32) {
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).expect("pinned shard1 failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed");
    let m = artifact.tokenizer();
    let tokenizer =
        Tokenizer::from_vocabulary(&m.model, &m.pre, m.tokens.clone(), m.merges.clone(), m.token_types.clone())
            .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    (artifact, tokenizer, eos)
}

fn bind_model(root: &Path, baseline: &Baseline) -> Bound {
    let fd = kar_descriptor();
    let (shard0, capture, capture_ns) = capture_shard0(fd);
    let (artifact, tokenizer, eos) = pinned_artifact(shard0);
    save_public_admission(root, baseline, &tokenizer);
    let inherited =
        InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE")).expect("inherited sealed KAR failed");
    let binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual KAR MTP binding failed");
    Bound { binding, inherited, tokenizer, eos, capture, capture_ns }
}

/// The pinned STRP profile file and its bytes, admitted before the Driver exists.
fn read_profile() -> (std::fs::File, Vec<u8>) {
    let mut profile_file = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000)
        .open(path("LELEKA_STRA169_EXPERT_PROFILE"))
        .expect("ROOT pinned STRP profile required");
    assert!(profile_file.metadata().unwrap().is_file());
    assert_eq!(profile_file.metadata().unwrap().len(), 196_632);
    let mut profile_bytes = Vec::new();
    profile_bytes.try_reserve_exact(196_632).expect("bounded profile allocation failed");
    Read::by_ref(&mut profile_file).take(196_633).read_to_end(&mut profile_bytes).unwrap();
    assert_eq!(profile_bytes.len(), 196_632);
    crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&profile_bytes)
        .expect("pure pinned profile admission failed before Driver");
    (profile_file, profile_bytes)
}

/// The resident expert bank report as the admission documents record it.
fn bank_report_json(r: &ResidentExpertSourceReport) -> Value {
    json!({
        "source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,
        "source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,
        "future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,
        "completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,
        "disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true
    })
}

/// Selected fresh binding only, before Driver/profile/session publication.
fn adopt_bank(binding: &mut ModelBinding, capture: ProvisionalExpertSource, root: &Path, capture_ns: u128) {
    let bank_started = Instant::now();
    let r = binding.adopt_resident_expert_capture(capture).expect("actual resident expert RAM bank admission failed");
    let bank_load_ns = bank_started.elapsed().as_nanos();
    save(
        root,
        "BANK-ADMISSION.json",
        &json!({"load_ns":bank_load_ns,"shard0_digest_capture_ns":capture_ns,
            "source_transport":"same-fd-full-sha-opaque-capture","report":bank_report_json(&r)}),
    );
}

/// The device owners of the adaptive policy, all on the same bounded Context.
struct AdaptiveOwners<'ctx> {
    output: OutputStage<'ctx, 'ctx>,
    kar: KarPleCache<'ctx>,
    dense: DenseWeightCache<'ctx>,
    moe: MoeWeightCache<'ctx>,
}

/// Load the owners; returns them with the nanoseconds the MoE preload took.
fn load_adaptive_owners<'ctx>(
    binding: &ModelBinding,
    context: &'ctx leleka_cuda_driver::Context<'ctx>,
    profile_bytes: &[u8],
) -> (AdaptiveOwners<'ctx>, u128) {
    let output = OutputStage::load_compact(binding, context).unwrap();
    let kar = KarPleCache::new(context, binding.kar_ple_binding().unwrap()).unwrap();
    // Profile admission observes all eager Dense/QSA/router and MTP owners.
    let dense = DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(binding, context).unwrap();
    let preload_started = Instant::now();
    let moe = MoeWeightCache::new_native_strata_adaptive_shared_permanent(binding, context, profile_bytes).unwrap();
    let preload_ns = preload_started.elapsed().as_nanos();
    (AdaptiveOwners { output, kar, dense, moe }, preload_ns)
}

/// Already qualified DirectDown/components are not replayed. Every case gets a fresh target/draft; one genuine
/// weight/cache owner load is shared.
fn run_candidate<'d>(
    binding: &ModelBinding,
    context: &Rc<leleka_cuda_driver::Context<'d>>,
    owners: &mut AdaptiveOwners<'d>,
    (tokenizer, eos): (&Tokenizer, u32),
) -> fivecase_runtime::FiveCaseReport {
    let shared = Shared { ready: AtomicBool::new(true), shutdown: AtomicBool::new(false), active: Mutex::new(None) };
    let mut inputs = Inputs {
        binding,
        output: &owners.output,
        kar: &mut owners.kar,
        moe: &mut owners.moe,
        dense: &owners.dense,
        tokenizer,
        context,
        eos,
        shared,
    };
    crate::qwen_forward::owner_wall_profile::arm().expect("actual owner wall profile admission failed");
    let (case_manifest, case_manifest_sha) = inputs.prepare_five_public_frames();
    fivecase_runtime::run_on_loaded_with_policy(&mut inputs, &case_manifest, &case_manifest_sha, POLICY)
}

/// The retained Native baseline, the metadata of the run and the fresh output directory.
fn start() -> (Baseline, Value, PathBuf) {
    assert_eq!(env::var("LELEKA_STRA169_RUN_PUBLIC_CANDIDATE_ONLY").as_deref(), Ok("yes"));
    let baseline = baseline();
    let hardware = metadata();
    (baseline, hardware, fresh_output_root())
}

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_strata_adaptive_slots() {
    let (baseline, hardware, root) = start();
    // One configured owner load and five fresh public sessions; no component
    // or Native inference replay is performed by this entry.
    let Bound { mut binding, inherited, tokenizer, eos, capture, capture_ns } = bind_model(&root, &baseline);
    let (profile_file, profile_bytes) = read_profile();
    adopt_bank(&mut binding, capture, &root, capture_ns);
    // Reuse the already verified bound tokenizer; no long request or Native inference.
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = json!(driver.version());
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let (mut owners, preload_ns) = load_adaptive_owners(&binding, context.as_ref(), &profile_bytes);
    drop((profile_file, profile_bytes));
    let candidate =
        catch_unwind(AssertUnwindSafe(|| run_candidate(&binding, &context, &mut owners, (&tokenizer, eos))));
    let closed = close_owners(&binding, owners, preload_ns);
    let torn = finish_teardown(binding, inherited, closed, close_context_flags(context));
    let cleanup = save_cleanup(&root, &hardware, &candidate, &torn);
    let candidate = resume_failures(candidate, cleanup);
    judge(&candidate, &torn, (&root, &hardware, &baseline), &driver_version);
}
