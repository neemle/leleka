//! Ordered Qwen composition. Until the downstream stage owners replace their
//! fail-closed shells, the first unsupported stage aborts and the transaction
//! is dropped without publishing session state.
#![allow(dead_code)]

use super::{
    contract::{Dimension, Error, LayerId, Position, Result, Stage, TokenId},
    gdn::GdnStage,
    gr::{GrRead, GrStage, InjectedResidual},
    input::InputStage,
    kar_ple_cache::KarPleCache,
    moe_expert::MoeExpertStage,
    moe_route::MoeRouteStage,
    output::OutputStage,
    qsa_attention::QsaAttentionStage,
    qsa_index::{QsaIndexStage, QsaPrepareRequest},
    session::{QwenSession, QwenStepTxn, TargetStepOrigin},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, BoundLayerKind, ModelBinding};

type StepCoreResult = (Option<TokenId>, Option<Box<[f32]>>);

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "executor_original_prompt.rs"]
pub(in crate::qwen_forward) mod original_prompt;
#[path = "executor_prefill_chunk.rs"]
mod prefill_chunk;
pub(crate) use prefill_chunk::PrefillChunkInputs;
pub(in crate::qwen_forward) use prefill_chunk::mtp_window::{VerificationChunk, VerificationSource, WindowCaches};

/// MTP input from one fully committed target step. No public constructor.
pub(crate) struct TargetStepProduct {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    predicted: TokenId,
    streams: Box<[f32]>,
    origin: TargetStepOrigin,
}

/// Completed known-next prefill residual. It contains no predicted token and
/// cannot be used for public generation or a speculative window.
pub(crate) struct PrefillStepProduct {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    streams: Box<[f32]>,
    origin: TargetStepOrigin,
}

/// This single ignored test compares cached forward to legacy replay across
/// actual reset of the same session, not two fresh requests.
/// All helpers disappear from serving builds. No tensor words enter logs or
/// assertion formatting; only equality and bounded counts are reported.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod reset_replay_sdet;

/// Fixed operator labels only; diagnostics never contain request/model data.
#[derive(Debug)]
enum ForwardPhase {
    Input,
    ReadAttention,
    Ple,
    Gdn,
    QsaIndex,
    QsaAttention,
    GrAttentionInject,
    GrFfn,
    MoeRoute,
    MoeExpert,
    GrFfnInject,
    Output,
}

use super::{dense_weight_cache::DenseWeightCache, moe_weight_cache::MoeWeightCache};
pub(crate) struct QwenForward;

#[cfg(test)]
mod tests;

mod impl_prefillstepproduct;
#[allow(unused_imports)]
use impl_prefillstepproduct::diagnose;
mod impl_qwenforward;
mod read_layer_attention;
mod step_layers;
mod step_request;
mod step_residual_capture;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use read_layer_attention::LayerEntry;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use read_layer_attention::prepare_layer_attention_micro;
#[allow(unused_imports)]
use read_layer_attention::read_layer_attention;
#[allow(unused_imports)]
use read_layer_attention::validate_descriptors;
#[allow(unused_imports)]
use read_layer_attention::validate_layer_plan;
pub(crate) use step_request::{StepCaches, StepPurpose, StepRequest};
