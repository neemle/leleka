//! The captured requests and the pinned model of the replay.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, OriginalServeStack, PathBuf, PrefixBudget, PrefixCacheOptions, PrefixConfig, PrefixTail,
    Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc, Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, ServeError,
    ServeRequest, Sha256, StackConfig, SupportedModelTuple, SyncSender, SystemClock, Tokenizer, Usage,
    VerifiedGgufFile, WindowWitness, env, required_path,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};

pub(super) fn number(name: &str, default: usize) -> usize {
    env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
}
/// The capture directory and the selected requests, in file-name order.
pub(super) fn captures() -> (PathBuf, Vec<PathBuf>) {
    let dir = required_path("LELEKA_REPLAY_DIR");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("capture directory unreadable")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("req-") && n.ends_with(".json"))
        })
        .collect();
    files.sort();
    let files: Vec<PathBuf> = files
        .into_iter()
        .skip(number("LELEKA_REPLAY_FIRST", 0))
        .take(number("LELEKA_REPLAY_COUNT", usize::MAX))
        .collect();
    assert!(!files.is_empty(), "no captured requests selected");
    (dir, files)
}
/// LELEKA_KAR_SPARSE_EXTENTS_SHA256=<64 hex>: the descriptor is a sparse memfd (`leleka seal-exec --sparse-ple`,
/// docs/kar-sparse-memfd.md); it is verified against the pinned digest of its extents instead of the archive's
/// SHA-256. Unset: the full archive, as always.
fn open_inherited(fd: u32) -> InheritedKarArchive {
    match env::var("LELEKA_KAR_SPARSE_EXTENTS_SHA256") {
        Ok(text) => {
            assert_eq!(text.len(), 64, "LELEKA_KAR_SPARSE_EXTENTS_SHA256 must be 64 hex digits");
            let digest: [u8; 32] = std::array::from_fn(|i| {
                u8::from_str_radix(&text[2 * i..2 * i + 2], 16).expect("LELEKA_KAR_SPARSE_EXTENTS_SHA256 must be hex")
            });
            InheritedKarArchive::open_sparse(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"), digest)
                .expect("sparse inherited KAR admission failed")
        }
        Err(_) => InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
            .expect("inherited KAR admission failed"),
    }
}
fn bind_inherited(artifact: Qwen4ExpArtifact) -> ModelBinding {
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let inherited = open_inherited(fd);
    ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed")
}
/// The pinned binding with its resident expert source, and the EOS of the pinned tokenizer.
pub(super) fn pinned() -> (ModelBinding, u32) {
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let eos = *artifact.tokenizer().special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
    // LELEKA_REPLAY_GGUF_PLE=1 (quality / speed study of `kar_source: none`, docs/experiments/kar-off-ab-5090.md):
    // no KAR archive at all, the per-layer n-gram (PLE) rows are read from the GGUF shard by the native reader (the
    // binding of the `qwen4exp-native-mtp-v1` load). Unset: the inherited KAR descriptor, as always.
    let gguf_ple = env::var("LELEKA_REPLAY_GGUF_PLE").is_ok_and(|v| v == "1");
    let mut binding = if gguf_ple {
        ModelBinding::from_artifact_with_pinned_mtp(
            artifact,
            &required_path("LELEKA_STRA169_MTP_PACK"),
            &required_path("LELEKA_STRA169_MTP_STAGING"),
        )
        .expect("pinned GGUF-PLE+MTP binding failed")
    } else {
        bind_inherited(artifact)
    };
    binding.load_resident_expert_source().expect("resident expert source load failed");
    if let Some(report) = leleka_model_format::huge_pages::settle() {
        eprintln!("{report}");
    }
    (binding, eos)
}
/// arms: `label=mode,...` with mode conv (the conversation cache) | off | prompt | reply (the prefix cache with that
/// tail mode); each arm is a fresh stack over the same loaded model. Default: one arm, the tail mode of
/// `LELEKA_REPLAY_PREFIX_TAIL`.
pub(super) fn arms() -> Vec<(String, String)> {
    match env::var("LELEKA_REPLAY_ARMS") {
        Ok(spec) => spec
            .split(',')
            .map(|a| {
                let (label, mode) = a.split_once('=').expect("LELEKA_REPLAY_ARMS: label=mode,...");
                (label.to_owned(), mode.to_owned())
            })
            .collect(),
        Err(_) => {
            vec![("replay".to_owned(), env::var("LELEKA_REPLAY_PREFIX_TAIL").unwrap_or_else(|_| "off".to_owned()))]
        }
    }
}
