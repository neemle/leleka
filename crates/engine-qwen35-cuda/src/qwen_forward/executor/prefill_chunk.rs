//! Candidate concrete layer-major composer with actual batch FFN GR injection.
//! Selected port retains actual micro-window GR/QKV owners across causal
//! attention, then completes the whole FFN GR bank. Qualification is pending.
#![allow(dead_code)]
use super::super::session::chunk::QwenChunkTxn;
use super::{
    BoundLayerKind, DenseWeightCache, Dimension, Error, ForwardPhase, GdnStage, GrStage, InjectedResidual, InputStage,
    KarPleCache, LayerEntry, LayerId, ModelBinding, MoeExpertStage, MoeRouteStage, MoeWeightCache, OutputStage,
    Position, QsaAttentionStage, QsaIndexStage, QwenForward, QwenSession, QwenStepTxn, Result, Stage,
    TargetStepProduct, TokenId, diagnose, prepare_layer_attention_micro, read_layer_attention, validate_layer_plan,
};
#[cfg(test)]
use super::{StepCaches, StepRequest};
#[derive(Clone, Copy)]
enum ChunkMoePolicy {
    Native,
    ExperimentalResidentMmq,
    ExperimentalRetainedGr,
    ExperimentalNativeIntegerIq3RetainedGr,
    ExperimentalMtpVerification,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    Layer0Diagnostic,
}
pub(in crate::qwen_forward) mod mtp_window;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod mmq_evaluation;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod window_numeric;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod native_mmq_evaluation;

mod target_step_product;
use target_step_product::chunk_diagnostic;
mod qwen_forward;
pub(crate) use qwen_forward::PrefillChunkInputs;
use qwen_forward::PrefillChunkPlan;
mod prepare_micro_ffn_rows;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use prepare_micro_ffn_rows::{MicroEnv, prepare_micro_ffn_rows};
mod prepare_q6_layer_columns;
use prepare_q6_layer_columns::prepare_q6_layer_columns;
mod check_chunk_on_loaded;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use check_chunk_on_loaded::check_chunk_on_loaded;
mod read_chunk_attention_ffn;
use read_chunk_attention_ffn::{AttentionHandoff, read_chunk_attention_ffn};
