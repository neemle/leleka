//! Groups the submodules `joint_chunk`, `prefill_chunk_cached_windowed`, `prefill_chunk_native_windowed` and 1 more.
//! Split out of `prefill_chunk` to keep its files under the line limit.

use super::{
    AttentionHandoff, BindingIdentity, BoundLayerKind, ChunkMoePolicy, DenseWeightCache, Dimension, Error,
    ForwardPhase, GdnStage, GrRead, GrStage, InjectedResidual, InputStage, KarPleCache, LayerEntry, LayerId, MicroEnv,
    ModelBinding, MoeExpertStage, MoeRouteStage, MoeWeightCache, OutputStage, Position, QsaAttentionStage,
    QsaIndexStage, QsaPrepareRequest, QwenChunkTxn, QwenForward, QwenSession, QwenStepTxn, Result, Stage, StepCaches,
    StepPurpose, StepRequest, TargetStepOrigin, TargetStepProduct, TokenId, VerificationChunk, VerificationSource,
    WindowCaches, chunk_diagnostic, diagnose, prefill_chunk, prepare_layer_attention_micro, prepare_micro_ffn_rows,
    prepare_q6_layer_columns, qwen_forward, read_chunk_attention_ffn, read_layer_attention, validate_layer_plan,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::{check_chunk_on_loaded, window_numeric};

mod joint_chunk;
#[allow(unused_imports)]
use joint_chunk::AllocationTrace;
pub(crate) use joint_chunk::PrefillChunkInputs;
pub(super) use joint_chunk::PrefillChunkPlan;
mod prefill_chunk_cached_windowed;
mod prefill_chunk_native_windowed;
mod prefill_chunk_planned;
