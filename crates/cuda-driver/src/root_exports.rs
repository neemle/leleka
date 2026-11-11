//! Plain `pub use` re-exports of the crate root, moved out of `lib.rs` by STRA-338 (the public paths are unchanged).

#[allow(unused_imports)]
use super::*;

pub use device_ref::DeviceRef;
pub use device_slab::{DeviceSlice, SlabAllocator, SlabPolicy, SlabStats};
pub use gdn_state_finite_guard::GdnStateFiniteGuard;
pub use head_greedy::{HEAD_GREEDY_WORKSPACE_BYTES, HeadGreedySelection, HeadGreedyWorkspace};
pub use mmq::resident::original_group::{
    OriginalMmqCopySchedule, OriginalMmqLayer, OriginalMmqOutput, OriginalStreamAllLayer, PrefetchSource,
    PrefetchTarget, RingExperts, original_mmq_group_bank_bytes,
};
pub use mmq::resident::{FiniteMmqOutput, MmqChunkActivation, MmqGroupActivation, MmqHidden, MmqWorkspace};
pub use mmq::{MmqExperiment, MmqFormat, MmqProfile, MmqRequest, MmqWeights};
pub use mtp_dense_kv::MTP_ORIGINAL_WINDOW;
pub use mtp_dense_kv::MtpDenseKvRing;
pub use mtp_dense_kv::{
    CompletedMtpAttention, CompletedMtpKvReplay, MtpInt8OwnerId, MtpInt8Snapshot, MtpOriginalInt8, MtpOriginalMixed,
    MtpOriginalQuery,
};
pub use original_expert_cache::{OriginalExpertCache, RefillBatchOptions};
pub use original_gpu_schedule::{
    OriginalCapture, OriginalCapturePolicy, OriginalEventKind, OriginalGpuEvent, OriginalGpuGraph, OriginalGpuStream,
    OriginalGraphFlight, OriginalGraphKey, OriginalGraphRegistry, OriginalGraphResources, OriginalStreamKind,
    OriginalWait,
};
pub use original_moe_prompt_device::{
    ExpertStreamLayer, OriginalLayerExpertSources, OriginalMoePromptDevice, OriginalMoePromptLayer, SharedExpertLayout,
};
pub use original_mtp_actor::{ActorRefusal as OriginalMtpActorRefusal, DraftSettings as OriginalMtpDraftSettings};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_mtp_actor::{OriginalMtpActor, OriginalMtpLoadEvidence, OriginalMtpLoadMeter, OriginalMtpLoadedParts};
pub use original_mtp_bank::{
    OriginalMtpLoadFailure, OriginalMtpRtBank, OriginalMtpRtTensor, OriginalMtpTensorKind,
    original_mtp_draft_vocab_bytes,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_mtp_draft_head::{FullForwardHead, OriginalMainHead, OriginalMtpDraftHead};
pub use original_mtp_loader::{
    CoupledPlan as OriginalMtpCoupledPlan, KvFormat as OriginalMtpKvFormat, KvMode as OriginalMtpKvMode,
    KvPlan as OriginalMtpKvPlan, LoaderError as OriginalMtpPlanError, OriginalMtpCapture, OriginalMtpKvStartup,
    OriginalMtpLoadPlan, WeightBankPlan as OriginalMtpWeightBankPlan, original_mtp_bind_reserve,
};
pub use original_prefill_arena::{OriginalPrefillArena, OriginalPromptLeaseIdentity, OriginalPromptRows};
pub use original_prefill_layout::{
    OriginalPrefillLayout, PrefillKvStage, PrefillLayoutOptions, PrefillPhase, PrefillSpan,
};
pub use original_session_state::{
    OriginalGeometryFacts, OriginalHostKv, OriginalIdxKind, OriginalKvLayer, OriginalKvPool, OriginalQsaFacts,
    OriginalRegion, OriginalRingBlocks, OriginalSessionBytes, OriginalSessionControl, OriginalSessionFacts,
};
pub use qsa_selected_kv::{QsaKvMisses, QsaSelectedKvProducts, QsaSelectedKvWorkspace};
pub use qwen_dispatch::fixed_operands::{
    GdnConvResult, GdnGates, GdnOutNormInput, GdnQkv, GdnStepProducts, GdnStepResult, GrReadInputs, GrReadOutputs,
    MtpDenseKv, MtpGrMlpOutputs, MtpGrMlpResidual, MtpGrProducts, MtpGrWeights, MtpQuantizedInput, MtpRingWindow,
    MtpS2SelectedExpert, MtpS2TileWeights, PleConvResult, QsaIndexAppendSource, QsaPackedKv, QsaPooledImage,
};
pub use qwen_dispatch::gr_batch_read::{GrMicroValues, GrMicrobatchRead};
pub use routed_group_workspace::RoutedColumnsLoan;
pub use routed_group_workspace::{RoutedDownShape, RoutedGroupWorkspace};
pub use routed_stage_finite_guard::{RoutedFiniteStage, RoutedStageFiniteGuard};
pub use serving_context::{
    KV_RESIDENT_DEFAULT_CELLS, KV_RESIDENT_MIN_CELLS, MAX_CONTEXT_CELLS, ServingContext, TRAINED_CONTEXT_CELLS,
    configure_kv_resident, configure_serving_context, kv_resident_cells, serving_context,
};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::batch_gr_preview::GrBatchModule;
pub use qwen_dispatch::batch_gr_preview::{GrInjectBuffers, GrNormBuffers};

pub use qwen_dispatch::qwen_shared_tail::{
    SharedDownKind, SharedExpertWeights, SharedExpertWorkspace, SharedGuKind, SharedTailCompletion, SharedTailRefusal,
};

// Additive closed MTP input transport owners.
pub use qwen_dispatch::gdn_closed_queue::{
    GdnConvBuffers, GdnOutNormBuffers, GdnQueueStage, GdnRecurrenceBuffers, GdnRowCompletion, GdnRowPrefix, GdnRowQueue,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::gdn_fused_t1::{
    GDN_FUSED_T1_PERSISTENT_BYTES, GDN_FUSED_T1_STATE_BYTES, GdnAbBuffers, GdnFusedCompletion, GdnFusedPrefix,
    GdnFusedStage, GdnFusedT1, GdnReplayBuffers,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(crate) use qwen_dispatch::gdn_native_batch::GdnGeometry;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::gdn_native_batch::{
    GDN_BATCH_EPSILON, GDN_BATCH_MAX_TOKENS, GdnBatchCompletion, GdnBatchPrefix, GdnBatchStage, GdnGemm,
    GdnNativeFormat, GdnPrefillBatch, GdnPromptOptions, GdnStream, GemmShape, OriginalGdnPromptDevice,
    OriginalGdnPromptState, OriginalGdnPromptWeights,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::moe_prefill_batch::{
    MOE_BATCH_MAX_TOKENS, MOE_BATCH_SCRATCH_BYTES, MoeBatchCompletion, MoeBatchPrefix, MoeBatchStage, MoeCombineInputs,
    MoePrefillBatch, MoeRouteBatch,
};
pub use qwen_dispatch::mtp_input_workspace::{MtpInputCompletion, MtpInputPrefix, MtpInputRefusal, MtpInputWorkspace};

pub use async_owned_copy::{CompletedOwnedCopy, MAX_ASYNC_COPY_PAIRS, OwnedCopyPairs, OwnedCopyPoll, PendingOwnedCopy};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use qwen_dispatch::gr_batch_inject_workspace::{
    GR_BATCH_INJECT_WORKSPACE_BYTES, GrBatchInjectShape, GrBatchInjectWorkspace, GrInjectInputs,
};
pub use routed_resident_queue::{
    RoutedResidentCompletion, RoutedResidentOutputs, RoutedResidentQueue, RoutedResidentRefusal, RoutedResidentWeights,
};

pub use mapped_expert_bank::{
    MappedExpertBank, MappedExpertCopyCompletion, MappedExpertCopyScratch, PendingMappedExpertCopy,
};
pub use qwen_dispatch::ple_closed_queue::{
    PleClosedCompletion, PleClosedParts, PleClosedQueue, PleClosedRefusal, PleClosedWeights,
};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use gdn_batch_gemm::NativeGdnGemm;
pub use native_batch_workspace::{NATIVE_BATCH_WORKSPACE_BYTES, NativeBatchWorkspace};
pub use ple_batch_queue::{
    PLE_BATCH_QUEUE_BYTES, PleBatchCompletion, PleBatchQueue, PleBatchRow, PleBatchSources, PleBf16Mode,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_native_batch::{
    QSA_NATIVE_BATCH_BYTES, QsaNativeBatchWorkspace, QsaNativeKind, QsaNativePacking, QsaNativeProjections,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_native_batch::{QsaGatedAttention, QsaInputWeights, QsaNativeWeight};
pub use qsa_native_decode::{QSA_NATIVE_DECODE_BYTES, QsaNativeDecode, QsaNativeDecodeCompletion};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_attention::{
    QSA_PROMPT_ATTENTION_BYTES, QsaAttendedKv, QsaAttentionInputs, QsaPromptAttention, QsaPromptAttentionCompletion,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_index::{
    OriginalQsaDeviceSelection, OriginalQsaPromptDevice, OriginalQsaPromptWeights, OriginalQsaResidentAppendTarget,
    QSA_PROMPT_INDEX_BYTES, QsaChunkPrior, QsaChunkRows, QsaIndexPrior, QsaKvAppendTarget, QsaPromptIndexPrefix,
    QsaPromptIndexState, QsaPromptIndexWorkspace, QsaPromptSelection, ResidentContinuation, ScalarStepRows,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_kv::{
    CompletedQsaKvAppend, QSA_PROMPT_MAPPED_HOST_BYTES, QSA_PROMPT_MAX_SNAPSHOT_METADATA_BYTES,
    QSA_PROMPT_MAX_SNAPSHOT_PAYLOAD_BYTES, QSA_PROMPT_RESIDENT_BYTES, QSA_PROMPT_STAGE_BYTES, QsaKvInputs,
    QsaKvOwnerId, QsaKvSnapshot, QsaPromptKv, QsaPromptStage,
};
pub use qsa_prompt_resolver::KvStreamCounters;
pub use qwen_dispatch::gr_native_batch::{GrNativeBatch, GrNativeProfile};

pub use gpu_report::gpu_kernel_report;
pub use native_prompt_device::{
    OriginalDeviceBlock, OriginalDeviceGrRead, OriginalDeviceNormedResidual, OriginalDeviceResidual,
    OriginalPleHistory, OriginalPromptDevice, PromptInputStage,
};
pub use original_sampler::{OriginalSampler, SampleRequest, SampleWindow, SamplerParams, SamplerPath};
pub use prefill_stage::{
    set_gdn_nostore_override as set_prefill_gdn_nostore_override, set_gdn_override as set_prefill_gdn_override,
};
pub use qsa_cluster::{requested as qsa_cluster_requested, set_override as set_qsa_cluster_override};
pub use qsa_late::set_override as set_qsa_late_override;
pub use qsa_late::set_topk_override as set_qsa_topk_override;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_native_decode::OriginalQsaResidentDecodeCompletion;
pub use qsa_native_gate::QsaNativeGate;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_attention::OriginalQsaResidentAttention;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_index::{
    OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, OriginalQsaResidentPromptDevice,
    OriginalQsaResidentScalarIndex, OriginalQsaResidentScalarSelection, OriginalQsaResidentSelection,
};
pub use qsa_prompt_kv::set_qsa_prefetch_override;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub use qsa_prompt_kv::{
    OriginalQsaMappedAppend, OriginalQsaMappedJournal, OriginalQsaMappedPrefix, OriginalQsaResidentTransport,
};

pub use mtp_dense_kv::{
    CompletedDraftKv, CompressedEmbedding, DraftKvFallback, DraftKvOutcome, DraftKvPolicy, DraftKvSources,
    OriginalMtpEmbedding, OriginalMtpPrefill, OriginalMtpPrefillWeights, PrefillRows, RecordRun,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use mtp_dense_kv::{
    CompletedOriginalMtpDraft, OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpForwardProgram,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix,
    OriginalMtpStepOutput,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use mtp_dense_kv::{OriginalMtpSkipPrior, OriginalMtpSkippedPrefix};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use native_parity::{
    NativeParity, NativeParityExpert, native_parity_embed_supported, native_parity_iq_supported,
    native_parity_row_bytes,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_expert_stager::{
    OriginalExpertStager, OriginalFileExpertBlob, OriginalStagerBatch, OriginalStagerCompleted, OriginalStagerJob,
    OriginalStagerOptions, OriginalStreamAll, OriginalStreamAllCompleted, OriginalStreamAllForward,
    OriginalStreamAllOptions,
};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use mtp_dense_kv::{
    OriginalMtpGrVariant, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    ScalarDraftKvSources,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use native_head::{
    NativeEmbedFlight, NativeHeadDispatch, NativeHeadFlight, NativeHeadPayload, NativeHeadProjectionFlight,
    NativeHeadSampling, NativeHeadSelection, OriginalNativeEmbed, OriginalNativeEmbedRows, OriginalNativeHead,
    OriginalNativeHeadGraphResources, OriginalNativeHeadRows, native_embed_supported, native_head_row_bytes,
    native_head_supported,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_file_expert_source::{
    OriginalFileExpertSource, OriginalFileSourceBlob, OriginalFileSourceCounters, OriginalResidentOptions,
    OriginalSourceSwap,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_gpu_schedule::OriginalStreamDrained;
pub use original_gpu_schedule::capture_timing as original_capture_timing;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_mtp_draft_round::{AcceptedWindow, DraftOutput, DraftSampling, DraftTarget, RepeatRowWindow};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_verify::chain::set_down_override as set_chain_down_override;
pub use original_verify::sm120::set_overrides as set_sm120_overrides;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_verify::{
    MAX_PCIE_FETCHES as ORIGINAL_VERIFY_MAX_PCIE_FETCHES, OriginalVerifier, OriginalVerifyBank,
    OriginalVerifyCanonicalGdn, OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyGdnJournal,
    OriginalVerifyGdnStage, OriginalVerifyGdnWeights, OriginalVerifyGeometry, OriginalVerifyGpuPlan,
    OriginalVerifyGraphResources, OriginalVerifyLayout, OriginalVerifyPcieSource, OriginalVerifyRearm,
    OriginalVerifyResources, OriginalVerifyRow, OriginalVerifySpan, OriginalVerifyWindow, OriginalVerifyWindowResult,
    OriginalVerifyWindowTokens,
};
// Live verifier release/diagnostic owner, profile report and completed-logit readout.
#[allow(unused_imports)]
pub use context_matvec_k_quant_projections::MatvecDims;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[allow(unused_imports)]
pub use device_buffer::chain_selects_mtp;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[allow(unused_imports)]
pub use device_buffer::chain_selects_mtp;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[allow(unused_imports)]
pub use device_buffer::set_chain_down_override;
pub use moe_group_down_columns::DownColumns;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_serve_assets::{
    OriginalAssetKind, OriginalAssetStatus, original_serve_asset_status, original_serve_assets_sealed,
    unsealed_original_serve_assets,
};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_verify::{
    ExpertTier, HcHalf, LogitRows, LogprobReadout, OriginalVerifyDiag, OriginalVerifyExpertLayout,
    OriginalVerifyProfile, OriginalVerifyWindowResources, PROFILE_STAMPS_PER_LAYER, PlanLayout, Projection,
    QuantSource, RowLogprob, Rows as OriginalVerifyRows, UNBOUND_PRODUCERS, WINDOW_LAYERS,
    WindowOps as OriginalVerifyWindowOps, WindowPolicy as OriginalVerifyWindowPolicy, analyse_row,
    logpos_topk_from_environment, original_verify_diagnostics, original_verify_live_count,
    original_verify_release_live, profile_stamp_slot, profile_stamp_words,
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
pub use prompt_sync_trace_types::ProjectionKind;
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
#[allow(unused_imports)]
pub use q5_kshape_types::DeviceBuffer;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use qsa_prompt_index::{OriginalQsaOwners, OriginalVerifyQsaJournal, OriginalVerifyRope};
