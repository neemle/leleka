//! Groups the submodules `joint_chunk`, `prefill_chunk_cached_windowed`, `prefill_chunk_native_windowed` and 1 more.
//! Split out of `prefill_chunk` to keep its files under the line limit.

use super::{
    AttentionHandoff, BoundLayerKind, ChunkMoePolicy, DenseWeightCache, Dimension, Error, ForwardPhase, GdnStage,
    GrStage, InjectedResidual, InputStage, KarPleCache, LayerEntry, LayerId, MicroEnv, ModelBinding, MoeExpertStage,
    MoeRouteStage, MoeWeightCache, OutputStage, Position, QsaAttentionStage, QsaIndexStage, QwenChunkTxn, QwenForward,
    QwenSession, QwenStepTxn, Result, Stage, TargetStepProduct, TokenId, chunk_diagnostic, diagnose,
    prepare_layer_attention_micro, prepare_micro_ffn_rows, prepare_q6_layer_columns, read_chunk_attention_ffn,
    read_layer_attention, validate_layer_plan,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::{check_chunk_on_loaded, window_numeric};

mod joint_chunk;
use joint_chunk::AllocationTrace;
pub(crate) use joint_chunk::PrefillChunkInputs;
pub(super) use joint_chunk::PrefillChunkPlan;
mod prefill_chunk_cached_windowed;
mod prefill_chunk_native_windowed;
mod prefill_chunk_planned;
