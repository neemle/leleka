//! Pinned model identity, resource limits and the operator-facing configuration types of the CUDA owner.
use super::*;

pub(super) const SHARD0: &str =
    "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3";
pub(super) const SHARD1: &str =
    "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113";
// SHA256(raw32 shard0 digest || raw32 shard1 digest), independently computed.
pub(super) const MODEL_DIGEST: &str =
    "sha256:80d5e3333801cedbca81a5c19c24ed6bb48fd56977acd190318f66b23a1766a3";
// SHA256 of the newline-terminated profile declaration documented below.
// leleka-native-v1\nmodel=<MODEL_DIGEST without prefix>\nqsa=fp16\nmtp=none\ngreedy=ordered-finite-logits\n
pub(super) const MODE_DIGEST: &str =
    "sha256:82b774f9c0daaf4290ae96b079224efea7da49dae74770cb32db3da69e4e3eb5";
pub(super) const KAR_PROFILE: &str = "qwen-iq3-s-l2-v4-ple";
pub(super) const NATIVE_MTP_PROFILE: &str = "qwen4exp-native-mtp-v1";
pub(super) const KAR_MTP_PROFILE: &str = "qwen4exp-kar-ple-mtp-v1";
pub(super) const INTEGER_WINDOWED_EXECUTION: &str =
    "experimental-native-integer-iq3-native-down-windowed256-retained-gr-native-t1";
pub(super) const PROMPT_LIMIT: usize = 1024 * 1024;
pub(super) const FRAME_LIMIT: usize = 64 * 1024;
pub(super) const OUTPUT_LIMIT: u32 = leleka_backend_api::MAX_OUTPUT_TOKENS;
pub(super) const QUEUE: usize = 16;
pub(super) const REPLY_TIMEOUT: Duration = Duration::from_secs(1200);
/// A reconfigure reopens the serve stack (about 25 s on the server; the weights stay loaded).
/// A reconfigure is reopening the serve stack (one engine per process): new generations are refused, retryable, meanwhile.
pub(super) static RECONFIGURING: AtomicBool = AtomicBool::new(false);
pub(super) const RECONFIGURE_TIMEOUT: Duration = Duration::from_secs(900);
// Explicit KAR/MTP files require private copies and complete pinned admission
// after the base GGUF hashes. Their cold physical load has a separate finite
// budget; ordinary controls and Native stay unchanged.
pub(super) const KAR_LOAD_REPLY_TIMEOUT: Duration = Duration::from_secs(7200);
pub(super) const BACKPRESSURE_TIMEOUT: Duration = Duration::from_secs(30);
pub(super) const GENERATION_TIMEOUT: Duration = Duration::from_secs(24 * 60 * 60);
pub(super) static INSTANCE: AtomicU64 = AtomicU64::new(1);

/// Operator-owned files must remain immutable until explicit unload.
pub struct NativeBackendConfig {
    pub shard0: PathBuf,
    pub shard1: PathBuf,
    pub gpu_device_ordinal: u32,
    pub gpu_budget_bytes: u64,
    pub context_tokens: u32,
    /// Local archive and private staging parent; never sourced from RPCs.
    pub kar_ple_source: Option<(PathBuf, PathBuf)>,
    /// Explicit presealed operator handle; mutually exclusive with kar_ple_source.
    pub kar_ple_inherited: Option<InheritedKarArchive>,
    /// Fixed draft pack and its private staging parent, operator supplied only.
    pub mtp_source: Option<(PathBuf, PathBuf)>,
    /// Optional KAR archive (+overlay) that supplies the routed experts at a
    /// runtime level 2..=5 instead of the GGUF/MMQ expert path. Operator
    /// supplied and SHA-256 pinned; exclusive with the optimized owners.
    pub kar_expert_source: Option<KarExpertSourceConfig>,
    /// EXPERIMENTAL Strata modes (Q4_0 / K8V4 / rotated KV, keyless V-only, KV streaming, control vectors).
    /// `Default` is all-off and changes nothing; an enabled mode is admitted, digest-mixed and probed, and is
    /// refused at Load until the forward pass consumes it (`experimental::FORWARD_CONSUMER_WIRED`).
    pub experimental: ExperimentalConfig,
}

/// Operator-owned immutable metadata; no file path or policy enters RPCs.
pub struct RankedExpertProfileSource {
    pub path: PathBuf,
    pub sha256: String,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OptimizedOwnerPolicy {
    Original,
    QueuedOwners,
    StreamedSpill,
    RetainedScratch,
    ResidentOwners,
    AdaptiveSlots,
}
pub(super) struct OptimizedBackendConfig {
    pub(super) ranked_profile: Option<RankedExpertProfileSource>,
    pub(super) policy: OptimizedOwnerPolicy,
}
/// What each optimized owner policy switches on; every flag is false without an optimized selection.
#[derive(Clone, Copy)]
pub(super) struct PolicyFlags {
    pub(super) queued_owners: bool,
    pub(super) streamed_spill: bool,
    pub(super) retained_scratch: bool,
    pub(super) resident_owners: bool,
    pub(super) adaptive_slots: bool,
}
impl PolicyFlags {
    pub(super) fn of(optimized: Option<&OptimizedBackendConfig>) -> Self {
        use OptimizedOwnerPolicy::{
            AdaptiveSlots, Original, ResidentOwners, RetainedScratch, StreamedSpill,
        };
        let policy = optimized.map(|options| options.policy);
        let one_of =
            |set: &[OptimizedOwnerPolicy]| policy.is_some_and(|policy| set.contains(&policy));
        Self {
            queued_owners: policy.is_some_and(|policy| policy != Original),
            streamed_spill: one_of(&[
                StreamedSpill,
                RetainedScratch,
                ResidentOwners,
                AdaptiveSlots,
            ]),
            retained_scratch: one_of(&[RetainedScratch, ResidentOwners, AdaptiveSlots]),
            resident_owners: one_of(&[ResidentOwners, AdaptiveSlots]),
            adaptive_slots: one_of(&[AdaptiveSlots]),
        }
    }
}
pub(super) struct OwnerExecution {
    pub(super) kind: EvaluationExecution,
    pub(super) optimized: Option<OptimizedBackendConfig>,
    /// The Original verified-window serve path (`backend_original_serve.rs`); exclusive with `optimized`.
    pub(super) original: Option<original_serve::OriginalServeOptions>,
}
pub(super) const OPTIMIZED_EXECUTION: &str =
    "experimental-iq3-integer-window256-mtp-selected-qsa-router-shared-tail-indexed-lru-v1";
pub(super) const QUEUED_OWNERS_EXECUTION: &str = "experimental-iq3-integer-window256-mtp-selected-qsa-router-shared-tail-indexed-lru-pinned-profile-queued-input-compact-head-gr-batch-v1";
pub(super) const ADAPTIVE_SLOTS_EXECUTION: &str = "experimental-iq3-window256-mtp-strata-adapt4-96-shared192-cpu-miss-event-refill-gdn-journal-incremental-prompt-gpu-seed-singleton-original-group16-v6";
pub(super) const RESIDENT_OWNERS_EXECUTION: &str = "experimental-iq3-window256-mtp-learned-main-shared192-gdn-device-journal-incremental-capture-original-v2";
pub(super) const RETAINED_SCRATCH_EXECUTION: &str =
    "experimental-iq3-window256-mtp-streamed-spill-retained-gdn-qk-qsa-attention-v1";
pub(super) const STREAMED_SPILL_EXECUTION: &str = "experimental-iq3-window256-mtp-queued-input-compact-head-gr-batch-digest-capture-spill-floor-1gib-v1";
pub(super) const ORIGINAL_SERVE_EXECUTION: &str =
    "experimental-original-mode17-verified-window-batched-prefill-mtp-cpu-expert-tier-v1";
pub(super) const RANKED_EXPERT_PROFILE_SHA: &str =
    "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf";
pub(super) const RANKED_EXPERT_PROFILE_BYTES: usize = 196632;

/// Provenance only: this descriptor does not attest a successful load.
pub fn pinned_model_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        family: "qwen4exp".into(),
        architecture: "qwen4exp".into(),
        artifact_digest: MODEL_DIGEST.into(),
        weight_format: "gguf:iq3_s".into(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EvaluationExecution {
    Native,
    ExperimentalResidentMmq,
    ExperimentalNativeResidentMmq,
    ExperimentalNativeIntegerIq3Mmq,
    ExperimentalWindowed256RetainedGr,
    ExperimentalNativeIntegerIq3Windowed256RetainedGr,
}
impl EvaluationExecution {
    pub(super) fn prefill_tile_cap(self) -> usize {
        match self {
            Self::ExperimentalWindowed256RetainedGr
            | Self::ExperimentalNativeIntegerIq3Windowed256RetainedGr => 256,
            _ => 64,
        }
    }
}

/// Validated sampling plan of a request: `None` keeps the ordinary greedy path
/// (temperature 0 and no penalty), `Some` carries the Original `SamplerParams` for
/// the host sampler. `entropy` seeds requests that carry no seed (Original `seed = 0`).
/// The CUDA ordinal of the loaded device, for the telemetry sampler (NVML indexes the same physical order).
pub(crate) static GPU_ORDINAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
