//! The one loaded owner of the PUBLIC candidate proofs: admission of the sealed inputs, the load, the ordered
//! teardown and the artifacts of it. The proofs differ only in the `Proof` hooks (`native_down_pair_proofs.rs`).
use super::{
    AtomicBool, BASELINE_SHA, Baseline, CAP, DenseWeightCache, GenerationRequest, InheritedKarArchive, Inputs, Instant,
    KAR_MTP_PROFILE, KarPleCache, MODEL_DIGEST, ModelBinding, MoeWeightCache, Mutex, OpenOptions, OpenOptionsExt,
    OutputStage, PathBuf, Qwen4ExpArtifact, Rc, Read, SHARD0, SHARD1, Shared, Tokenizer, Value, VerifiedGgufFile,
    baseline, env, json, metadata, path, request, save, sha,
};
use crate::qwen_forward::owner_wall_profile::{self, Sample};
use leleka_model_format::qwen4exp::{ProvisionalExpertSource, ResidentExpertSourceReport};
use std::os::unix::fs::PermissionsExt;

const PROFILE_LEN: usize = 196_632;

/// One failed or passed assertion that is decided at teardown and asserted afterwards.
pub(super) type Check = (bool, &'static str);
pub(super) struct Case {
    pub(super) req: GenerationRequest,
    pub(super) ids: Vec<u32>,
}
/// What a proof reports of its cache owners: the profile JSON and the assertions on the witnesses.
pub(super) struct MoeFacts {
    pub(super) json: Option<Value>,
    pub(super) checks: Vec<Check>,
}
/// Borrowed state a generation needs besides the loaded owner.
pub(super) struct RunCtx<'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) context: &'a Rc<leleka_cuda_driver::Context<'ctx>>,
    pub(super) eos: u32,
    pub(super) case: &'a Case,
}
/// What the finished proof is judged on, after every attempted teardown.
pub(super) struct Finish<R> {
    pub(super) root: PathBuf,
    pub(super) hardware: Value,
    pub(super) baseline: Baseline,
    pub(super) case: Case,
    pub(super) driver_version: Value,
    pub(super) report: R,
    pub(super) recorded: Value,
    pub(super) td: Teardown,
}
pub(super) trait Proof {
    type Report;
    /// Opens shard 0 with the incremental expert capture.
    fn incremental_capture(&self) -> bool {
        false
    }
    fn dense<'c>(&self, binding: &ModelBinding, context: &'c leleka_cuda_driver::Context<'_>) -> DenseWeightCache<'c>;
    fn moe<'c>(
        &self,
        binding: &ModelBinding,
        context: &'c leleka_cuda_driver::Context<'_>,
        profile: &[u8],
    ) -> MoeWeightCache<'c>;
    fn generate<'ctx>(&self, owner: &mut Owner<'ctx, '_>, run: &RunCtx<'_, 'ctx>) -> Self::Report;
    fn moe_facts(&self, moe: &MoeWeightCache<'_>, binding: &ModelBinding, preload_ns: u128) -> MoeFacts;
    fn dense_check(&self, _dense: &DenseWeightCache<'_>) -> Option<Check> {
        None
    }
    /// The cache counters before the first and after the last request of the report.
    fn cache_bounds(report: &Self::Report) -> (Value, Value);
    /// Saves the report artifact; returns the JSON saved.
    fn record(&self, root: &std::path::Path, report: &Self::Report) -> Value;
    fn after_teardown(&self, _report: &mut Self::Report) {}
    fn conclude(&self, finish: Finish<Self::Report>);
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
    // Existing identical GDN recurrence was qualified in cdb5ec8a and current15b3.
    // Root runs only the new GDN full-products entry in this component cohort.
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    fd
}
fn open_artifact(fd: u32, incremental: bool) -> (Qwen4ExpArtifact, ProvisionalExpertSource, u128) {
    // Observation only. Missing/invalid inherited FD defers capture refusal;
    // the original later InheritedKarArchive gate remains authoritative.
    let observed_kar = std::fs::File::open(format!("/proc/self/fd/{fd}")).ok();
    let shard0_started = Instant::now();
    let shard0_path = path("LELEKA_STRA169_IQ3S_SHARD0");
    let opened = if incremental {
        Qwen4ExpArtifact::open_shard0_with_expert_capture_incremental(&shard0_path, SHARD0, observed_kar.as_ref())
    } else {
        Qwen4ExpArtifact::open_shard0_with_expert_capture(&shard0_path, SHARD0, observed_kar.as_ref())
    };
    let (shard0, capture) = opened.expect("pinned shard0 failed");
    let capture_ns = shard0_started.elapsed().as_nanos();
    drop(observed_kar);
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).expect("pinned shard1 failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed");
    (artifact, capture, capture_ns)
}
fn pinned_tokenizer(artifact: &Qwen4ExpArtifact) -> (Tokenizer, u32) {
    let m = artifact.tokenizer();
    let tokenizer =
        Tokenizer::from_vocabulary(&m.model, &m.pre, m.tokens.clone(), m.merges.clone(), m.token_types.clone())
            .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    (tokenizer, eos)
}
fn renderer_sha() -> String {
    sha(include_bytes!("../../../../gateway-text/src/prompt.rs"))
}
fn baseline_admission_json() -> Value {
    json!({"baseline_sha256":BASELINE_SHA,"retained_run":"24993ad2-9c7c-4a90-bfac-3e6e0b5685c1",
        "retained_source_sha256":"ea8b6183c4f9bb5851054f908913d87b06c896c6408e8b737b97da77e3aba7e1",
        "actual_baseline_phase":"warm","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,
        "renderer_source_sha256":renderer_sha(),"framed_ids_match":true,"context_tokens":262144,
        "temperature_milli":0,"max_output_tokens":CAP,"historical_timing_used":false,
        "baseline_campaign_succeeded":false})
}
fn frame_json(case: &Case) -> Value {
    json!({"renderer_source_sha256":renderer_sha(),"framed_prompt":case.req.prompt,
        "framed_prompt_sha256":sha(case.req.prompt.as_bytes()),"input_token_ids":case.ids,
        "framed_count":case.ids.len(),"model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0})
}
fn admit_request(root: &std::path::Path, tokenizer: &Tokenizer, baseline: &Baseline) -> Case {
    let (req, ids, canonical) = request(tokenizer);
    assert_eq!(ids, baseline.input_ids);
    assert_eq!(ids.len(), 202);
    let case = Case { req, ids };
    save(root, "BASELINE-ADMISSION.json", &baseline_admission_json());
    save(root, "PUBLIC-REQUEST.json", &canonical);
    save(root, "FRAME.json", &frame_json(&case));
    case
}
fn bind_model(artifact: Qwen4ExpArtifact, inherited: &InheritedKarArchive) -> ModelBinding {
    ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
        &leleka_model_format::verify_stamp::VerifyPolicy::default(),
    )
    .expect("actual KAR MTP binding failed")
}
pub(super) fn bank_json(r: &ResidentExpertSourceReport) -> Value {
    json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,
        "source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,
        "future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,
        "completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,
        "disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true})
}
fn adopt_bank(root: &std::path::Path, binding: &mut ModelBinding, capture: ProvisionalExpertSource, capture_ns: u128) {
    // Selected fresh binding only, before Driver/profile/session publication.
    let bank_started = Instant::now();
    let r = binding.adopt_resident_expert_capture(capture).expect("actual resident expert RAM bank admission failed");
    let bank_load_ns = bank_started.elapsed().as_nanos();
    save(
        root,
        "BANK-ADMISSION.json",
        &json!({"load_ns":bank_load_ns,"shard0_digest_capture_ns":capture_ns,
            "source_transport":"same-fd-full-sha-opaque-capture","report":bank_json(&r)}),
    );
}

/// The sealed ranked expert profile: the open file stays until the caches have been built from its bytes.
pub(super) struct Profile {
    file: std::fs::File,
    bytes: Vec<u8>,
}
impl Profile {
    fn open() -> Self {
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(0x20000)
            .open(path("LELEKA_STRA169_EXPERT_PROFILE"))
            .expect("ROOT pinned STRP profile required");
        assert!(file.metadata().unwrap().is_file());
        assert_eq!(file.metadata().unwrap().len(), PROFILE_LEN as u64);
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(PROFILE_LEN).expect("bounded profile allocation failed");
        Read::by_ref(&mut file).take(PROFILE_LEN as u64 + 1).read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes.len(), PROFILE_LEN);
        crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&bytes)
            .expect("pure pinned profile admission failed before Driver");
        Profile { file, bytes }
    }
    fn release(self) {
        drop(self.file);
        drop(self.bytes);
    }
}

/// Everything admitted on the host before the Driver is loaded.
pub(super) struct Host {
    pub(super) root: PathBuf,
    pub(super) hardware: Value,
    pub(super) baseline: Baseline,
    pub(super) tokenizer: Tokenizer,
    pub(super) eos: u32,
    pub(super) case: Case,
    pub(super) binding: ModelBinding,
    pub(super) inherited: InheritedKarArchive,
    pub(super) profile: Profile,
}
impl Host {
    pub(super) fn admit(proof: &impl Proof) -> Host {
        assert_eq!(env::var("LELEKA_STRA169_RUN_PUBLIC_CANDIDATE_ONLY").as_deref(), Ok("yes"));
        let baseline = baseline();
        let hardware = metadata();
        let root = prepare_root();
        let fd = inherited_fd();
        let (artifact, capture, capture_ns) = open_artifact(fd, proof.incremental_capture());
        let (tokenizer, eos) = pinned_tokenizer(&artifact);
        let case = admit_request(&root, &tokenizer, &baseline);
        let inherited =
            InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE")).expect("inherited sealed KAR failed");
        let mut binding = bind_model(artifact, &inherited);
        let profile = Profile::open();
        adopt_bank(&root, &mut binding, capture, capture_ns);
        Host { root, hardware, baseline, tokenizer, eos, case, binding, inherited, profile }
    }
}

/// The loaded caches and output head of the one admitted owner.
pub(super) struct Owner<'ctx, 'driver> {
    pub(super) output: OutputStage<'ctx, 'driver>,
    pub(super) kar: KarPleCache<'ctx>,
    pub(super) dense: DenseWeightCache<'ctx>,
    pub(super) moe: MoeWeightCache<'ctx>,
    preload_ns: u128,
}
/// The counters read from the caches before they are closed.
pub(super) struct OwnerCounters {
    pub(super) shared_tail_rows: u64,
    pub(super) lru: (u64, u64, u64),
    pub(super) lru_metadata_bytes: Option<usize>,
    pub(super) mtp_input: u64,
    pub(super) router_rows: Option<u64>,
    pub(super) gr_batch: u64,
    pub(super) compact_head: u64,
}
/// What the ordered teardown of the owner established.
pub(super) struct Witnessed {
    pub(super) oracle_disabled: bool,
    pub(super) moe_closed: bool,
    pub(super) dense_closed: bool,
    pub(super) counters: OwnerCounters,
    pub(super) facts: MoeFacts,
    pub(super) dense_check: Option<Check>,
}
pub(super) struct Teardown {
    pub(super) head: Witnessed,
    pub(super) synchronized: bool,
    pub(super) allocated: usize,
    pub(super) context_closed: bool,
    pub(super) bank_after: Option<ResidentExpertSourceReport>,
    pub(super) owner_wall: Result<[Sample; 6], &'static str>,
}
impl<'ctx, 'driver> Owner<'ctx, 'driver> {
    pub(super) fn load<P: Proof>(
        proof: &P,
        binding: &ModelBinding,
        context: &'ctx leleka_cuda_driver::Context<'driver>,
        profile: Profile,
    ) -> Self {
        let output = OutputStage::load_compact(binding, context).unwrap();
        let kar = KarPleCache::new(context, binding.kar_ple_binding().unwrap()).unwrap();
        // Profile admission observes all eager Dense/QSA/router and MTP owners.
        let dense = proof.dense(binding, context);
        let preload_started = Instant::now();
        let moe = proof.moe(binding, context, &profile.bytes);
        let preload_ns = preload_started.elapsed().as_nanos();
        profile.release();
        Owner { output, kar, dense, moe, preload_ns }
    }
    /// The borrowed inputs of the actual generation, with the owner wall profile armed.
    pub(super) fn armed_inputs<'a>(&'a mut self, run: &RunCtx<'a, 'ctx>) -> Inputs<'a, 'ctx, 'driver> {
        let inputs = Inputs {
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
        owner_wall_profile::arm().expect("actual owner wall profile admission failed");
        inputs
    }
    /// Witnesses, then closes the caches and the output head, in the order of the original proofs.
    pub(super) fn teardown<P: Proof>(self, proof: &P, binding: &ModelBinding) -> Witnessed {
        let Owner { output, kar, dense, moe, preload_ns } = self;
        let oracle_disabled = crate::qwen_forward::oracle_capture::disable(&output).is_ok();
        let shared_tail_rows = moe.test_shared_tail_witness();
        let lru = moe.test_lru_witness();
        let lru_metadata_bytes = moe.test_lru_metadata_bytes().ok();
        let facts = proof.moe_facts(&moe, binding, preload_ns);
        let mtp_input = moe.test_mtp_input_completions();
        let moe_closed = moe.close().is_ok();
        let router_rows = dense.test_router_witness().ok();
        let gr_batch = dense.test_gr_batch_completions();
        let dense_check = proof.dense_check(&dense);
        let dense_closed = dense.close().is_ok();
        drop(kar);
        let compact_head = output.test_compact_completions();
        drop(output);
        let counters =
            OwnerCounters { shared_tail_rows, lru, lru_metadata_bytes, mtp_input, router_rows, gr_batch, compact_head };
        Witnessed { oracle_disabled, moe_closed, dense_closed, counters, facts, dense_check }
    }
}
