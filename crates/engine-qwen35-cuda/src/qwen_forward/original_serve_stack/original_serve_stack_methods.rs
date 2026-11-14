//! The methods of `OriginalServeStack`, grouped by phase: open, prefill, decode, the serve step, teardown and metrics.
//! Separate from `original_serve_stack`, which holds the type and its fields.

use super::{
    AssembleFailure, AssembleInputs, Began, ChunkOutcome, Clock, Context, CpuExpertPool, DecodeGraphKey,
    DecodeResources, DenseWeightCache, DeviceBuffer, DeviceRef, DraftAttachmentTables, DraftAttachmentTarget, Ended,
    Error, ExecutorSizing, ExecutorTarget, ExpertBlobSizes, ExpertTierConfig, GpuExpertPool, GraphReuse, HostOwners,
    KarPleCache, LOAN_TIER_ROWS, LoanTier, MTP_RESIDENT_CELLS, ModelBinding, MoeWeightCache, NativeHeadDispatch,
    NativeServePort, OriginalDraftCheckpoint, OriginalExpertCache, OriginalMtpFullOwner, OriginalMtpFullPolicy,
    OriginalMtpRequest, OriginalNativeOutput, OriginalNativePenaltyHistory, OriginalPrefillArena,
    OriginalPromptEmbedding, OriginalPromptExecutor, OriginalPromptInput, OriginalServeEngine, OriginalServeHost,
    OriginalServePool, OriginalServeSettings, OriginalServeStack, OriginalSessionCheckpoint, OriginalSpecController,
    OriginalVerifyExpertFormats, PARKED_BYTES_PER_TOKEN, PARKED_STATE_ESTIMATE, PINNED_MODEL, PLE_HISTORY_BYTES,
    PLE_SCRATCH_BYTES, PlanLimits, PrefillLayoutOptions, PrefixMatch, PrefixServe, PrefixSummary, PromptChunk,
    PromptOptions, PromptPath, PromptPlan, PromptWeights, QwenSession, Rc, RearmSeed, RequestSampling, ResidencyState,
    Result, ResumeDevice, ResumePoint, RopeConstants, RtMtpLoad, SeedReport, ServeConversation, ServeError,
    ServeFailure, ServeOutcome, ServeRequest, SpecError, StackBlock, StackConfig, StackPoint, StackState, TailMode,
    TierState, TtftMarks, VOCABULARY, VerifyWeights, Why, assemble_with_window_fallback, at, cluster_topk_requested,
    dbg_el, decode_graph_reuse, disassemble, expert_formats, failure, mtp_full_policy, mtp_scalar_policy,
    operator_line, operator_note, operator_text, original_serve_residency, original_serve_seed, plan_error,
    prefill_bytes, prefill_layout_options, profile, report_kernel_selection, run_request, seed_ple_history,
    serve_request, tier_for, vram_note,
};

mod decode_phase_steps;
use decode_phase_steps::{
    QsaOwnerHome, QsaOwners, RefillOwners, TierResources, assemble_decode, decode_pcie_mode, gpu_expert_pool,
    narrow_window_policy, resolve_assembled, return_owners, settle_deferred_refill,
};
mod decode_teardown;
use decode_teardown::{Ending, retire_kept, teardown_decode};
mod executor_opening;
use executor_opening::ExecutorOpening;
mod open_phase_steps;
use open_phase_steps::{
    Policies, Weights, check_open, load_weights, open_executor, serve_policies, share_rt_dense_roles,
};
mod open_cache_steps;
use open_cache_steps::{loan_ladder, log_open_inventory, open_expert_cache, open_prefix};
mod serve_request_step;
use serve_request_step::{ServeEnv, serve_over_host};
mod original_serve_stack_decode_phase;
mod original_serve_stack_memory_classes;
mod original_serve_stack_metrics_close;
mod original_serve_stack_open;
mod original_serve_stack_prefill_chunk;
mod original_serve_stack_prefill_phase;
