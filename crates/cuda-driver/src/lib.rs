//! Opt-in CUDA Driver context and bounded byte buffers, without inference.
//!
//! Enable `cuda-driver` and explicitly call [`Driver::load`] on Linux 64-bit.
//! Resources are confined to their creating thread and borrow their owners.
//! Copies stage owned bytes and synchronize before publishing host output.
//! A failed synchronization poisons the context and intentionally leaks the
//! bounded staging allocation: completion cannot safely be inferred from an
//! error, including a subsequent context-destruction result.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

// Windows: `libc::dlopen` and friends resolve to the shim (Linux keeps the real libc crate).
#[cfg(windows)]
extern crate leleka_libc_shim as libc;
macro_rules! bringup_trace {
    ($($arg:tt)*) => {
        if $crate::bringup_trace_enabled() {
            eprintln!($($arg)*);
        }
    };
}
pub(crate) use bringup_trace;

use std::{
    cell::{Cell, RefCell},
    fmt,
    marker::PhantomData,
    rc::Rc,
};

pub mod compute_drain;
mod device_slab;
#[allow(unsafe_code)]
mod ffi;
pub mod vram_ledger;
pub use device_slab::{DeviceSlice, SlabAllocator, SlabPolicy, SlabStats};
mod deferred_status;
pub mod nvml;
#[allow(unsafe_code)]
mod original_gpu_schedule;
pub use original_gpu_schedule::{
    OriginalCapture, OriginalCapturePolicy, OriginalEventKind, OriginalGpuEvent, OriginalGpuGraph, OriginalGpuStream,
    OriginalGraphFlight, OriginalGraphKey, OriginalGraphRegistry, OriginalGraphResources, OriginalStreamKind,
    OriginalWait,
};
mod original_expert_cache;
mod original_expert_slots;
pub use original_expert_cache::OriginalExpertCache;
mod original_moe_prompt_device;
pub use original_moe_prompt_device::{OriginalMoePromptDevice, OriginalMoePromptLayer};
mod original_prefill_arena;
pub use original_prefill_arena::{OriginalPrefillArena, OriginalPromptLeaseIdentity, OriginalPromptRows};
mod original_prefill_layout;
pub use original_prefill_layout::{
    OriginalPrefillLayout, PrefillKvStage, PrefillLayoutOptions, PrefillPhase, PrefillSpan,
};
mod head_greedy;
pub use head_greedy::{HEAD_GREEDY_WORKSPACE_BYTES, HeadGreedySelection, HeadGreedyWorkspace};
mod gdn_state_finite_guard;
pub use gdn_state_finite_guard::GdnStateFiniteGuard;
mod routed_group_workspace;
mod routed_stage_finite_guard;
pub use routed_group_workspace::RoutedColumnsLoan;
pub use routed_group_workspace::RoutedGroupWorkspace;
pub use routed_stage_finite_guard::{RoutedFiniteStage, RoutedStageFiniteGuard};
mod gr_read_guard;
mod mmq;
mod mmq_native;
pub(crate) use mmq::resident::original_group::prefetch_point;
pub use mmq::resident::original_group::{
    OriginalMmqCopySchedule, OriginalMmqLayer, OriginalMmqOutput, original_mmq_group_bank_bytes,
};
pub use mmq::resident::{FiniteMmqOutput, MmqChunkActivation, MmqGroupActivation, MmqHidden, MmqWorkspace};
pub use mmq::{MmqExperiment, MmqFormat, MmqProfile, MmqWeights};
use mmq_native::NativeWeights;
mod moe_group_down_columns;
mod moe_group_projection;
mod mtp_dense_kv;
mod original_mtp_actor;
mod original_mtp_bank;
mod original_mtp_coupled;
mod original_mtp_loader;
mod original_mtp_rt;
pub use original_mtp_actor::{ActorRefusal as OriginalMtpActorRefusal, DraftSettings as OriginalMtpDraftSettings};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_mtp_actor::{OriginalMtpActor, OriginalMtpLoadEvidence, OriginalMtpLoadMeter};
pub use original_mtp_bank::{
    OriginalMtpLoadFailure, OriginalMtpRtBank, OriginalMtpRtTensor, OriginalMtpTensorKind,
    original_mtp_draft_vocab_bytes,
};
pub use original_mtp_loader::{
    CoupledPlan as OriginalMtpCoupledPlan, KvFormat as OriginalMtpKvFormat, KvMode as OriginalMtpKvMode,
    KvPlan as OriginalMtpKvPlan, LoaderError as OriginalMtpPlanError, OriginalMtpCapture, OriginalMtpKvStartup,
    OriginalMtpLoadPlan, WeightBankPlan as OriginalMtpWeightBankPlan, original_mtp_bind_reserve,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_mtp_draft_head;
mod original_mtp_draft_vocab;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_mtp_draft_head::OriginalMtpDraftHead;
mod original_session_state;
pub use original_session_state::{
    OriginalGeometryFacts, OriginalHostKv, OriginalIdxKind, OriginalKvLayer, OriginalKvPool, OriginalQsaFacts,
    OriginalRegion, OriginalSessionBytes, OriginalSessionControl, OriginalSessionFacts,
};
mod qwen_dispatch;
pub use qwen_dispatch::gr_batch_read::{GrMicroValues, GrMicrobatchRead};
mod qsa_selected_kv;
mod serving_context;
pub use mtp_dense_kv::MTP_ORIGINAL_WINDOW;
pub use mtp_dense_kv::MtpDenseKvRing;
pub use mtp_dense_kv::{
    CompletedMtpAttention, CompletedMtpKvReplay, MtpInt8OwnerId, MtpInt8Snapshot, MtpOriginalInt8, MtpOriginalMixed,
    MtpOriginalQuery,
};
pub use qsa_selected_kv::{QsaSelectedKvProducts, QsaSelectedKvWorkspace};
pub use serving_context::{
    KV_RESIDENT_DEFAULT_CELLS, KV_RESIDENT_MIN_CELLS, MAX_CONTEXT_CELLS, ServingContext, TRAINED_CONTEXT_CELLS,
    configure_kv_resident, configure_serving_context, kv_resident_cells, serving_context,
};
#[allow(unsafe_code)]
mod qwen_ffi;

/// Per-command timing of the batched prompt producers (bring-up profiling only).
pub mod command_profile;
pub mod experimental;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub mod experimental_gpu;
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "experimental_gpu_smoke.rs"]
mod experimental_gpu_smoke;
pub mod host_profile;
pub mod kar_decode_levels;
// Pure selection/geometry half of the Original QSA prompt-attention variants (any host).
pub mod qsa_prompt_attention_select;
// Pure scheduling model of the Original Prefill::run (expert stream plan, PLE read-ahead, fusion, hand-off).
pub mod original_prefill_schedule;
// Pure halves of small Original kernels/host files: prefill/moe_mmq.cu copy1/strata_q2/iota, core/device.cu.
pub mod device_arena;
pub mod mmq_original_prefill_misc;
// Pure half of the Original native_flash_attn.cu (admission, geometry, step rule, FP64 specification).
pub mod native_flash_attn;
pub mod s_gemv_legacy;
// Closed driver programs for native_flash_attn / s_gemv_legacy / device_poison: pins, entry signatures, argument slots (pure half).
pub mod closed_kernels;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub mod closed_kernels_gpu;
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "closed_kernels_gpu_smoke.rs"]
mod closed_kernels_gpu_smoke;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub mod kar_decode_levels_gpu;
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "kar_decode_levels_gpu_smoke.rs"]
mod kar_decode_levels_gpu_smoke;
#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod original_prefill_schedule_crosscheck;
// Model-free stress of DMA out of a read-only file mapping that is page-locked in place, under working-set trimming (Windows only).
#[cfg(all(test, windows, feature = "cuda-driver", target_pointer_width = "64"))]
#[path = "mapped_file_dma_stress_gpu.rs"]
mod mapped_file_dma_stress_gpu;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_down_pack_gpu.rs"]
mod moe_down_pack_gpu_tests;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "ple_value_full_gpu.rs"]
mod ple_value_full_gpu_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../tests/projection_family_oracle.rs"]
mod family_expectations;
#[cfg(test)]
mod family_tests;

// Isolated preview only; absent from the serving qualification map.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub mod q6_layer_preview;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::batch_gr_preview::GrBatchModule;

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "grouped_down_columns_gpu.rs"]
mod grouped_down_columns_gpu;

pub use qwen_dispatch::qwen_shared_tail::{
    SharedDownKind, SharedExpertWeights, SharedExpertWorkspace, SharedGuKind, SharedTailCompletion, SharedTailRefusal,
};

// Additive closed MTP input transport owners.
pub use qwen_dispatch::gdn_closed_queue::{GdnQueueStage, GdnRowCompletion, GdnRowPrefix, GdnRowQueue};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::gdn_fused_t1::{
    GDN_FUSED_T1_PERSISTENT_BYTES, GDN_FUSED_T1_STATE_BYTES, GdnFusedCompletion, GdnFusedPrefix, GdnFusedStage,
    GdnFusedT1,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::gdn_native_batch::{
    GDN_BATCH_EPSILON, GDN_BATCH_MAX_TOKENS, GdnBatchCompletion, GdnBatchPrefix, GdnBatchStage, GdnGemm,
    GdnNativeFormat, GdnPrefillBatch, GdnStream, GemmShape, OriginalGdnPromptDevice, OriginalGdnPromptWeights,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::moe_prefill_batch::{
    MOE_BATCH_MAX_TOKENS, MOE_BATCH_SCRATCH_BYTES, MoeBatchCompletion, MoeBatchPrefix, MoeBatchStage, MoePrefillBatch,
    MoeRouteBatch,
};
pub use qwen_dispatch::mtp_input_workspace::{MtpInputCompletion, MtpInputPrefix, MtpInputRefusal, MtpInputWorkspace};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::gr_batch_inject_workspace::{
    GR_BATCH_INJECT_WORKSPACE_BYTES, GrBatchInjectShape, GrBatchInjectWorkspace,
};

// Separately selected asynchronous owned-copy adapter; original APIs unchanged.
#[allow(unsafe_code)]
mod api;
mod async_owned_copy;
pub use async_owned_copy::{CompletedOwnedCopy, MAX_ASYNC_COPY_PAIRS, OwnedCopyPairs, OwnedCopyPoll, PendingOwnedCopy};

// Explicit experimental resident pipeline; original entry bodies remain unchanged.
mod routed_resident_queue;
pub use routed_resident_queue::{
    RoutedResidentCompletion, RoutedResidentQueue, RoutedResidentRefusal, RoutedResidentWeights,
};

pub use qwen_dispatch::ple_closed_queue::{
    PleClosedCompletion, PleClosedParts, PleClosedQueue, PleClosedRefusal, PleClosedWeights,
};

mod mapped_expert_bank;
pub use mapped_expert_bank::{
    MappedExpertBank, MappedExpertCopyCompletion, MappedExpertCopyScratch, PendingMappedExpertCopy,
};

pub use qwen_dispatch::gr_native_batch::{GrNativeBatch, GrNativeProfile};

// Explicit Original prefill transport; no default selection or public raw spans.
#[allow(unsafe_code)]
pub(crate) mod ple_batch_ffi;
mod ple_batch_queue;
pub use ple_batch_queue::{PLE_BATCH_QUEUE_BYTES, PleBatchCompletion, PleBatchQueue, PleBatchRow, PleBf16Mode};

mod native_batch_workspace;
pub use native_batch_workspace::{NATIVE_BATCH_WORKSPACE_BYTES, NativeBatchWorkspace};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gdn_batch_gemm;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use gdn_batch_gemm::NativeGdnGemm;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_native_batch;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_native_batch::{
    QSA_NATIVE_BATCH_BYTES, QsaNativeBatchWorkspace, QsaNativeKind, QsaNativePacking, QsaNativeProjections,
};

// Literal Original QSA prompt index assets share the admitted native stream.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod qsa_index_ffi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_index;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_index::{
    OriginalQsaDeviceSelection, OriginalQsaPromptDevice, OriginalQsaPromptWeights, QSA_PROMPT_INDEX_BYTES,
    QsaPromptIndexPrefix, QsaPromptIndexState, QsaPromptIndexWorkspace, QsaPromptSelection,
};

// Genuine page4 INT8 owners and literal Original prompt/decode programs.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_native_decode;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_attention;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod qsa_prompt_attention_ffi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod qsa_prompt_host_ffi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_kv;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_resolver;
pub use qsa_prompt_resolver::KvStreamCounters;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod kv_stream_gpu;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_native_decode::{QSA_NATIVE_DECODE_BYTES, QsaNativeDecode, QsaNativeDecodeCompletion};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_attention::{
    QSA_PROMPT_ATTENTION_BYTES, QsaAttentionInputs, QsaPromptAttention, QsaPromptAttentionCompletion,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_kv::{
    CompletedQsaKvAppend, QSA_PROMPT_MAPPED_HOST_BYTES, QSA_PROMPT_MAX_SNAPSHOT_METADATA_BYTES,
    QSA_PROMPT_MAX_SNAPSHOT_PAYLOAD_BYTES, QSA_PROMPT_RESIDENT_BYTES, QSA_PROMPT_STAGE_BYTES, QsaKvInputs,
    QsaKvOwnerId, QsaKvSnapshot, QsaPromptKv, QsaPromptStage,
};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_native_decode::OriginalQsaResidentDecodeCompletion;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_attention::OriginalQsaResidentAttention;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_index::{
    OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, OriginalQsaResidentPromptDevice,
    OriginalQsaResidentScalarIndex, OriginalQsaResidentScalarSelection, OriginalQsaResidentSelection,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_kv::{
    OriginalQsaMappedAppend, OriginalQsaMappedJournal, OriginalQsaMappedPrefix, OriginalQsaResidentTransport,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod moe_prompt_packet_copy;
mod qsa_native_gate;
pub use qsa_native_gate::QsaNativeGate;

#[allow(unsafe_code)]
mod arch_ptx;
mod gpu_report;
mod original_sampler;
mod original_sampler_params;
mod sealed_ptx;
pub use gpu_report::gpu_kernel_report;
#[allow(unsafe_code)]
mod original_sampler_ffi;
#[allow(unsafe_code)]
mod original_sampler_mapped;
#[cfg(feature = "sm86")]
mod sm86_table;
pub use original_sampler::{OriginalSampler, SamplerParams, SamplerPath};

mod launch_ex;
mod native_prompt_device;
mod prefill_stage;
mod qsa_cluster;
mod qsa_late;
pub use native_prompt_device::{
    OriginalDeviceBlock, OriginalDeviceGrRead, OriginalDeviceNormedResidual, OriginalDeviceResidual,
    OriginalPleHistory, OriginalPromptDevice, PromptInputStage,
};
pub use prefill_stage::{
    set_gdn_nostore_override as set_prefill_gdn_nostore_override, set_gdn_override as set_prefill_gdn_override,
};
pub use qsa_cluster::{requested as qsa_cluster_requested, set_override as set_qsa_cluster_override};
pub use qsa_late::set_override as set_qsa_late_override;
pub use qsa_late::set_topk_override as set_qsa_topk_override;
pub use qsa_prompt_kv::set_qsa_prefetch_override;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use mtp_dense_kv::OriginalMtpSkippedPrefix;
pub use mtp_dense_kv::{
    CompletedDraftKv, DraftKvFallback, DraftKvOutcome, DraftKvPolicy, OriginalMtpEmbedding, OriginalMtpPrefill,
    OriginalMtpPrefillWeights,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use mtp_dense_kv::{
    CompletedOriginalMtpDraft, OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpForwardProgram,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix,
    OriginalMtpStepOutput,
};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_expert_stager;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_expert_stager::{
    OriginalExpertStager, OriginalFileExpertBlob, OriginalStagerBatch, OriginalStagerCompleted, OriginalStagerJob,
    OriginalStagerOptions, OriginalStreamAll, OriginalStreamAllCompleted, OriginalStreamAllForward,
    OriginalStreamAllOptions,
};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod native_parity;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod native_parity_ffi;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use native_parity::{
    NativeParity, NativeParityExpert, native_parity_embed_supported, native_parity_iq_supported,
    native_parity_row_bytes,
};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use mtp_dense_kv::{
    OriginalMtpGrVariant, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_gpu_schedule::OriginalStreamDrained;
pub use original_gpu_schedule::capture_timing as original_capture_timing;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod native_head;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use native_head::{
    NativeEmbedFlight, NativeHeadDispatch, NativeHeadFlight, NativeHeadProjectionFlight, NativeHeadSampling,
    NativeHeadSelection, OriginalNativeEmbed, OriginalNativeEmbedRows, OriginalNativeHead,
    OriginalNativeHeadGraphResources, OriginalNativeHeadRows, native_embed_supported, native_head_row_bytes,
    native_head_supported,
};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_file_expert_source;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_file_expert_source::{
    OriginalFileExpertSource, OriginalFileSourceBlob, OriginalFileSourceCounters, OriginalResidentOptions,
    OriginalSourceSwap,
};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) mod original_verify;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_verify::chain::set_down_override as set_chain_down_override;
pub use original_verify::sm120::set_overrides as set_sm120_overrides;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_verify::{
    MAX_PCIE_FETCHES as ORIGINAL_VERIFY_MAX_PCIE_FETCHES, OriginalVerifier, OriginalVerifyBank,
    OriginalVerifyCanonicalGdn, OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyGdnJournal,
    OriginalVerifyGdnStage, OriginalVerifyGdnWeights, OriginalVerifyGeometry, OriginalVerifyGpuPlan,
    OriginalVerifyGraphResources, OriginalVerifyLayout, OriginalVerifyPcieSource, OriginalVerifyResources,
    OriginalVerifyRow, OriginalVerifySpan, OriginalVerifyWindow, OriginalVerifyWindowResult,
};
// Live verifier release/diagnostic owner, profile report and completed-logit readout.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_verify::{
    ExpertTier, HcHalf, OriginalVerifyDiag, OriginalVerifyExpertLayout, OriginalVerifyProfile,
    OriginalVerifyWindowResources, PROFILE_STAMPS_PER_LAYER, PlanLayout, Projection, QuantSource, RowLogprob,
    Rows as OriginalVerifyRows, UNBOUND_PRODUCERS, WINDOW_LAYERS, WindowOps as OriginalVerifyWindowOps,
    WindowPolicy as OriginalVerifyWindowPolicy, analyse_row, logpos_topk_from_environment, original_verify_diagnostics,
    original_verify_live_count, original_verify_release_live, profile_stamp_slot, profile_stamp_words,
    record_window as record_original_verify_window, top_k, write_original_verify_diagnostics, write_row_line,
    write_window_logprobs,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_verify::{
    HcHalfBuffers, HcLayerBuffers, HcOutputBuffers, OriginalVerifyExpertFormats, OriginalVerifyGdnProjections,
    OriginalVerifyGrBinding, OriginalVerifyMoeBinding, OriginalVerifyMoeLayerWeights, OriginalVerifyNativeMatrix,
    OriginalVerifyProjBinding, OriginalVerifyQsaBinding, OriginalVerifyQsaKvBinding, OriginalVerifyQsaLayerWeights,
    OriginalVerifyQsaPolicy, OriginalVerifyQsaProjections, PLE_SCRATCH_BYTES, PleBuffers, PleKeyBuffer, QsaRope,
    unsealed_window_assets,
};
#[cfg(all(
    feature = "cuda-driver",
    feature = "expert-tier-probe",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub use original_verify::{OriginalExpertTierProbe, expert_probe_geometry};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use qsa_prompt_index::{OriginalVerifyQsaJournal, OriginalVerifyRope};

// Which compiled assets the Original serve stack needs, and which of them are sealed in this build.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_serve_assets;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_serve_assets::{
    OriginalAssetKind, OriginalAssetStatus, original_serve_asset_status, original_serve_assets_sealed,
    unsealed_original_serve_assets,
};
// Session-lineage reads over the verifier QSA journal (see the file header).
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_serve_access;

mod bringup_trace_enabled_fn;
#[allow(unused_imports)]
pub(crate) use bringup_trace_enabled_fn::bringup_trace_enabled;
#[allow(unused_imports)]
use bringup_trace_enabled_fn::combine;
#[allow(unused_imports)]
use bringup_trace_enabled_fn::valid_size;
mod impl_projectionkind;
#[allow(unused_imports)]
use impl_projectionkind::projection_ranges;
#[allow(unused_imports)]
use impl_projectionkind::projection_shape;
#[allow(unused_imports)]
use impl_projectionkind::q4_k_native_indices_fit;
#[allow(unused_imports)]
use impl_projectionkind::q5_k_shape;
mod q6_k_shape_fn;
#[allow(unused_imports)]
use q6_k_shape_fn::matvec_allocations;
#[allow(unused_imports)]
use q6_k_shape_fn::matvec_shape;
#[allow(unused_imports)]
use q6_k_shape_fn::q6_k_shape;
#[allow(unused_imports)]
use q6_k_shape_fn::vector_shape;
mod impl_context;
mod impl_context_2;
mod impl_context_3;
mod impl_context_4;
mod impl_context_5;
mod impl_context_6;
mod impl_devicebuffer;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[allow(unused_imports)]
pub use impl_devicebuffer::chain_selects_mtp;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[allow(unused_imports)]
pub use impl_devicebuffer::chain_selects_mtp;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[allow(unused_imports)]
pub use impl_devicebuffer::set_chain_down_override;

mod prompt_sync_trace_types;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Bf16ProjectionShape;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Context;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::DenseFormat;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Device;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Driver;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Error;
#[allow(unused_imports)]
use prompt_sync_trace_types::FixedKernel;
#[allow(unused_imports)]
use prompt_sync_trace_types::FixedOperation;
#[allow(unused_imports)]
use prompt_sync_trace_types::FixedPairKernels;
#[allow(unused_imports)]
pub(crate) use prompt_sync_trace_types::PoisonCell;
#[allow(unused_imports)]
use prompt_sync_trace_types::ProjectionKernels;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::ProjectionKind;
#[allow(unused_imports)]
use prompt_sync_trace_types::ProjectionShape;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::ProjectionSpec;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::PromptSyncTrace;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Q5KProjectionShape;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Q6KProjectionShape;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::Result;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::RoutedFormat;
#[allow(unused_imports)]
pub use prompt_sync_trace_types::RoutedGateUpQ8;
mod q5_kshape_types;
#[allow(unused_imports)]
use q5_kshape_types::CurrentGuard;
#[allow(unused_imports)]
pub use q5_kshape_types::DeviceBuffer;
#[allow(unused_imports)]
use q5_kshape_types::MatvecShape;
#[allow(unused_imports)]
use q5_kshape_types::Q5KShape;
#[allow(unused_imports)]
use q5_kshape_types::Q6KShape;
