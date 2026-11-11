//! The Original serving stack: every model-lifetime owner of the `generate.cpp` mode17 serve path, opened
//! once, and the per-request flow over them (prompt conditioning with the batched Original prefill, then the
//! verified-window decode with MTP drafting).
//!
//! Lifetime of the pieces: the dense weights, the MoE arena cache, the native head/embedding, the target
//! session, the prompt executor (which owns the MTP actor and the twelve resident QSA layers), the MTP draft
//! session, the prefill arena, the penalty-history stage and the PLE history image live as long as the
//! stack. Each request resets them to the empty prompt (the checkpoints taken at load, re-stamped onto the
//! current branch generation), conditions the prompt through the executor, and then hands the QSA owners to a
//! freshly assembled native Verifier for the decode phase; the verifier is closed and the owners are taken
//! back afterwards (see `original_serve_verifier`). With `StackConfig::conversation` set, generate.cpp's
//! conversation cache decides where a request starts reading instead (`original_serve_conversation`);
//! without it every request starts at position 0.
//!
//! With `StackConfig::expert_tier` on, the stack also owns the VRAM expert tier (`original_serve_residency`):
//! the cache is opened last, filled from the profile, lent to the prompt path for each chunk and refilled
//! before the decode phase (on every exit path), whose windows compute the resident experts on the GPU.
//!
//! Nothing here computes a model number. Where an asset or a producer the Original needs is not available the
//! error comes from its owner and is surfaced untouched (`ServeFailure`).
use super::{
    contract::{Error, Result},
    dense_weight_cache::DenseWeightCache,
    executor::original_prompt::{
        ChunkCaches, ChunkDraft, ExecutorSizing, ExecutorTarget, OriginalPromptExecutor, PromptChunkSource,
        PromptChunkTarget, embedding::OriginalPromptEmbedding,
    },
    kar_ple_cache::KarPleCache,
    moe_weight_cache::MoeWeightCache,
    original_mtp_full_owner::{
        DraftAttachmentTables, DraftAttachmentTarget, OriginalMtpFullOwner, OriginalMtpRequest, RtMtpLoad,
    },
    original_serve_config::{
        ExpertBlobSizes, RopeConstants, expert_formats, mtp_full_policy, mtp_scalar_policy, prefill_layout_options,
    },
    original_serve_engine::{OriginalServeEngine, OriginalServeSettings, ServeOutcome, serve_request},
    original_serve_host::{HostOwners, OriginalServeHost, RequestSampling},
    original_serve_native::NativeServePort,
    original_serve_pool::{CpuExpertPool, OriginalServePool},
    original_serve_profile as profile,
    original_serve_request::{RequestOwners, ServeDevice, ServeError, ServeRequest, run_request},
    original_serve_residency::{self, ExpertTierConfig, GpuExpertPool, ResidencyState},
    original_serve_seed::{self, SeedReport},
    original_serve_verifier::{
        AssembleFailure, AssembleInputs, DecodeResources, PLE_HISTORY_BYTES, RearmSeed, ServeFailure, VerifyWeights,
        assemble_with_window_fallback, cluster_topk_requested, disassemble, seed_ple_history,
    },
    original_spec_controller::{OriginalSpecController, SpecError},
    output_native::{OriginalNativeOutput, OriginalNativePenaltyHistory},
    prompt_device_rows::PromptWeights,
    session::{
        QwenSession,
        original_prompt::{
            OriginalPromptInput, OriginalSessionCheckpoint, ParkedBlock, ParkedSession, draft::OriginalDraftCheckpoint,
        },
    },
};
use crate::backend::original_prompt::{PlanError, PlanLimits, PromptOptions, PromptPath, PromptPlan, ResumePoint};
use crate::model_binding::qwen4exp_input::ModelBinding;
use leleka_context::memory_plan::KvFormat;
use leleka_cuda_driver::{
    Context, DeviceBuffer, DeviceRef, NativeHeadDispatch, OriginalExpertCache, OriginalMtpFullPolicy,
    OriginalMtpScalarPolicy, OriginalPrefillArena, OriginalVerifyExpertFormats, PLE_SCRATCH_BYTES,
    PrefillLayoutOptions,
};
use std::{path::PathBuf, rc::Rc, time::Instant};

/// One timed, measured step of opening the stack: the load ledger records what it cost in host and device memory.
macro_rules! staged {
    ($name:expr, $ctx:expr, $body:expr) => {{
        let __stage = crate::memory_governor::begin($name, Some($ctx));
        let __result = $body;
        crate::memory_governor::end(__stage, Some($ctx));
        __result
    }};
}

#[path = "original_serve_conversation.rs"]
mod conversation;
pub(crate) use conversation::{ConversationConfig, TURN_TOKEN};
use conversation::{ResumeDevice, ServeConversation};

#[path = "original_serve_prefix.rs"]
mod prefix;
use crate::prefix_cache::{ByteSize, PrefixMatch, PrefixSummary};
use leleka_obs::time::{AnyClock, Clock};
use prefix::{ChunkOutcome, PrefixDevice, PrefixServe};
pub(crate) use prefix::{PrefixBudget, PrefixConfig, TailMode};

/// Stage marks of one request's time to first token (milliseconds since `serve` was entered).
#[derive(Clone, Copy, Debug)]
struct TtftMarks {
    started: Option<Instant>,
    resumed: f64,
    prefilled: f64,
    assembled: f64,
    first_round: f64,
}

/// The digest of the pinned model's first shard: part of the prefix cache's namespace.
const PINNED_MODEL: &str = "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3";

/// Prompt-chunk capacities the Original prefill admits (`PromptPlan::new`), ascending.
pub(crate) const ADMITTED_CAPACITIES: [usize; 10] = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 32768];
/// The default chunk. The Original sizes it from the free expert-cache slots (`--prefill-auto`); with no GPU
/// expert tier there is no slot count to derive it from, so the operator picks it (the arena is a few GiB at
/// 8192) and a hardware run settles the default.
pub(crate) const DEFAULT_CAPACITY: usize = 2048;
/// `qsa_kv_resident_min()`: the shipped resident draft-K/V budget in cells.
const MTP_RESIDENT_CELLS: u64 = 20_480;
const CPU_WORKERS: i32 = 15;
const VOCABULARY: u32 = 248_320;

/// Operator-visible choices of the stack.
#[derive(Clone, Debug)]
pub(crate) struct StackConfig {
    pub(crate) capacity: usize,
    /// The request ceiling (`--max-context`): at most the process serving cell count.
    pub(crate) max_context: i64,
    /// `--mtp DIR`: the Original-literal RT directory; `None` takes the digest-pinned pack of the binding.
    pub(crate) rt_directory: Option<PathBuf>,
    pub(crate) coupled: bool,
    pub(crate) cpu_workers: i32,
    /// Read the verifier's GDN/PLE state back into the session at the end of every request (needed only by
    /// a consumer that reuses the session; the default reset-per-request flow skips the 110 MB transfer).
    pub(crate) settle_state: bool,
    /// `--kv`: QSA K/V storage. Only `int8` (the production `--kv int8`) has sealed owners; fp16, q4_0 and
    /// k8v4 are refused (docs/kv-streaming.md).
    pub(crate) kv_format: KvFormat,
    /// `--kv-resident N`: cells of each QSA layer kept in VRAM, the rest streamed from pinned host memory
    /// (raised to 20480; 0 = the whole context). Default 32768, the window every earlier build used.
    pub(crate) kv_resident: usize,
    /// generate.cpp's conversation cache (`--prompt-cache` and friends); on by default with the Original's
    /// settings (`--prompt-cache 6`). `None` reads every request from the empty prompt.
    pub(crate) conversation: Option<ConversationConfig>,
    /// The cross-session prefix cache (`--prefix-cache-mib`, `docs/prefix-cache.md`). When it is on it REPLACES the
    /// conversation cache: the prompt is read on a token grid and any request resumes from the deepest checkpoint
    /// that is a prefix of its prompt, whichever session built it. `None` (the default) leaves the conversation
    /// cache in charge.
    pub(crate) prefix: Option<PrefixConfig>,
    /// The VRAM expert tier (`--expert-cache`, `--expert-cache-per-layer`, `--expert-profile`, `--pcie-frac`,
    /// `--adapt-every/--adapt-swaps`). Off by default: every routed expert on the CPU pool.
    pub(crate) expert_tier: ExpertTierConfig,
    /// Smaller prompt loans for smaller chunks (`LELEKA_PREFILL_LOAN_TIERS=1`; off: every chunk borrows the full loan
    /// of `capacity`).
    pub(crate) loan_tiers: bool,
    /// The time of the request phases, the prefix cache's retention and the seed plan (the system clock by default).
    pub(crate) clock: AnyClock,
}

/// One rung of the loan ladder: the arena layout for chunks of at most `rows` rows and the slots it needs.
#[derive(Clone, Copy, Debug)]
struct LoanTier {
    rows: usize,
    layout: PrefillLayoutOptions,
    slots: usize,
}

/// Chunk sizes (rows) that get their own, smaller loan below the configured capacity.
const LOAN_TIER_ROWS: [usize; 2] = [512, 2048];

/// One conversation checkpoint of the stack: the session's Original checkpoint and the draft ring's snapshot,
/// taken together at a published prompt-chunk boundary.
struct StackPoint<'ctx> {
    session: OriginalSessionCheckpoint<'ctx>,
    draft: OriginalDraftCheckpoint,
}

/// A prefix-cache checkpoint of the stack: the session's recurrent state and the draft ring's snapshot at one grid
/// point.
struct StackState {
    session: ParkedSession,
    draft: OriginalDraftCheckpoint,
}
/// The K/V cells and index rows of one block of the twelve resident QSA layers.
struct StackBlock(ParkedBlock);
/// Bytes of one cell across the twelve layers: INT8 K+V with scales (1056 B) and the pooled index key (128 B).
const PARKED_BYTES_PER_TOKEN: usize = 12 * (1056 + 128);
/// Expected size of a parked state before one was measured (GDN/PLE images, the draft ring, the index tails).
const PARKED_STATE_ESTIMATE: usize = 120 << 20;

pub(crate) struct OriginalServeStack<'a, 'ctx> {
    binding: &'a ModelBinding,
    context: &'ctx Context<'ctx>,
    config: StackConfig,
    policy: ServePolicy,
    // The empty-prompt lineage taken at load: the reset target of every request.
    empty_session: OriginalSessionCheckpoint<'ctx>,
    empty_draft: OriginalDraftCheckpoint,
    /// The conversation cache (checkpoints hold priors and snapshots of the owners below: dropped first).
    conversation: Option<ServeConversation<StackPoint<'ctx>>>,
    /// The prefix cache (`StackConfig::prefix`); replaces `conversation` when set.
    prefix: Option<PrefixServe<StackState, StackBlock>>,
    state: RequestState,
    /// The assembled decode graphs kept for the next request (`LELEKA_DECODE_GRAPH_REUSE`): dropped before the
    /// owners they read.
    held: GraphReuse<DecodeResources<'ctx>>,
    // Owners, dependents first (fields drop in declaration order).
    history: OriginalNativePenaltyHistory<'ctx>,
    ple_history: DeviceRef<'ctx>,
    ple_scratch: DeviceRef<'ctx>,
    /// The prompt path's own buffers; `None` while it borrows the expert cache's last slots instead.
    arena: Option<OriginalPrefillArena<'ctx, 'ctx>>,
    /// The VRAM expert tier (`None`: off).
    expert_cache: Option<OriginalExpertCache<'ctx>>,
    tier: TierState,
    executor: OriginalPromptExecutor<'ctx>,
    draft: super::session::original_prompt::draft::OriginalDraftSession<'ctx>,
    session: QwenSession<'ctx>,
    pool: CpuExpertPool<'a>,
    kar: Option<KarPleCache<'ctx>>,
    moe: MoeWeightCache<'ctx>,
    dense: DenseWeightCache<'ctx>,
    output: OriginalNativeOutput<'ctx>,
    embedding: OriginalPromptEmbedding<'ctx>,
}

/// The owners one batched prompt chunk needs, so the chunk runs over the stack's own buffers or a loan.
struct PromptChunk<'s, 'ctx> {
    binding: &'s ModelBinding,
    executor: &'s mut OriginalPromptExecutor<'ctx>,
    dense: &'s DenseWeightCache<'ctx>,
    session: &'s mut QwenSession<'ctx>,
    source: &'s Rc<OriginalPromptInput>,
    kar: Option<&'s mut KarPleCache<'ctx>>,
    moe: &'s mut MoeWeightCache<'ctx>,
    draft: &'s mut super::session::original_prompt::draft::OriginalDraftSession<'ctx>,
    embedding: &'s OriginalPromptEmbedding<'ctx>,
    scalar_policy: &'s OriginalMtpScalarPolicy,
}

static DBG_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod lifecycle_fake;

// The reuse policy ahead of its stack wiring (see its module doc): driven by the lifecycle fake until then.
#[allow(dead_code)]
pub(crate) mod decode_graph_reuse;
use decode_graph_reuse::{Began, DecodeGraphKey, Ended, GraphReuse, Why};
mod stack_groups;
use stack_groups::{RequestState, ServePolicy, TierState};
mod stack_config_and_ttft_marks;
#[allow(unused_imports)]
use stack_config_and_ttft_marks::at;
#[allow(unused_imports)]
use stack_config_and_ttft_marks::failure;
#[allow(unused_imports)]
use stack_config_and_ttft_marks::plan_error;
#[allow(unused_imports)]
use stack_config_and_ttft_marks::prefill_bytes;
#[allow(unused_imports)]
use stack_config_and_ttft_marks::tier_for;
mod original_serve_stack_methods;
mod prompt_chunk;
#[allow(unused_imports)]
pub(crate) use prompt_chunk::dbg_el;
#[allow(unused_imports)]
use prompt_chunk::operator_line;
#[allow(unused_imports)]
use prompt_chunk::operator_note;
#[allow(unused_imports)]
use prompt_chunk::operator_text;
#[allow(unused_imports)]
use prompt_chunk::report_kernel_selection;
#[allow(unused_imports)]
use prompt_chunk::vram_note;
mod original_serve_stack_device_ports;
