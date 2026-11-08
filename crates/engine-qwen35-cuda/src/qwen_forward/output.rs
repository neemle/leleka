//! Fixed Q6_K output head and deterministic greedy selection.
#![allow(dead_code)]

use super::contract::{Dimension, Error, FiniteF32, LayerId, Position, Result, Stage, TokenId};
use super::gr::{GrStage, InjectedResidual};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, OutputBindingError, OutputWeights};
use leleka_cuda_driver::{
    Context, DeviceBuffer, HEAD_GREEDY_WORKSPACE_BYTES, HeadGreedySelection, HeadGreedyWorkspace, Q6KProjectionShape,
};

const VOCABULARY: usize = 248_320;
const EMBEDDING: usize = 2_560;
const OUTPUT_WEIGHT_BYTES: usize = 521_472_000;
const ACTIVATION_BYTES: usize = EMBEDDING * 4;
const LOGIT_BYTES: usize = VOCABULARY * 4;
const Q8_SCRATCH_BYTES: usize = (EMBEDDING / 32) * 36;
const Q8_STATUS_BYTES: usize = 4;
const OUTPUT_STAGE_BUDGET: usize =
    OUTPUT_WEIGHT_BYTES + ACTIVATION_BYTES + LOGIT_BYTES + Q8_SCRATCH_BYTES + Q8_STATUS_BYTES;

/// A loaded, binding-specific output head. The large weight matrix remains
/// resident on its Context across token steps; each call owns only its
/// activation, candidate logits and fixed Q6 quantizer scratch.
pub(crate) struct OutputStage<'context, 'driver> {
    context: &'context Context<'driver>,
    binding: BindingIdentity,
    weights: DeviceBuffer<'context>,
    compact: std::cell::RefCell<Option<HeadGreedyWorkspace<'context>>>,
    // Armed by the backend for one non-greedy request only; see step_sampler.rs.
    sampler: std::cell::RefCell<Option<super::step_sampler::StepSampler>>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    compact_completions: std::cell::Cell<u64>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    reset_replay_record: std::cell::Cell<bool>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    reset_replay_logits: std::cell::RefCell<Option<Box<[u32]>>>,
}

/// No partially written logits are exposed. The complete vocabulary has
/// passed finite checks; full values or the genuine selected result belong to
/// this token step.
pub(super) struct FiniteLogits {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    values: LogitValues,
}

/// The logits row being produced: the binding it belongs to, the token it follows and the position it is for.
pub(super) struct LogitsRow {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
}

/// The injected residual of the final layer a compact argmax was computed for, with that layer.
pub(super) struct ResidualAtLayer<'a> {
    residual: &'a InjectedResidual,
    layer: LayerId,
}

/// Authentic selected head result for one real pending final row. The private
/// constructor below consumes a completed vocabulary witness; callers cannot
/// substitute an arbitrary token as the MTP shifted final input.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) struct OriginalPromptSample {
    binding: BindingIdentity,
    phase: std::rc::Rc<super::session::original_prompt::OriginalPromptPhase>,
    token: TokenId,
    position: Position,
    next: TokenId,
    conditioning: bool,
}

// Both alternatives are completed provider products. Compact never stands in
// for an empty vector: it owns the driver's genuine full-vocabulary witness.
enum LogitValues {
    Full(Box<[FiniteF32]>),
    Compact(HeadGreedySelection),
    // The token already drawn from the complete vector by the armed request sampler.
    Selected(TokenId),
}

#[cfg(test)]
mod tests;

mod original_prompt_sample;
mod output_stage;
mod output_stage_test_replay;
#[allow(unused_imports)]
use output_stage_test_replay::binding_error;
#[allow(unused_imports)]
use output_stage_test_replay::combine;
#[allow(unused_imports)]
use output_stage_test_replay::decode_logits;
#[allow(unused_imports)]
use output_stage_test_replay::driver_error;
#[allow(unused_imports)]
use output_stage_test_replay::encode_activation;
#[allow(unused_imports)]
pub(super) use output_stage_test_replay::greedy;
#[allow(unused_imports)]
use output_stage_test_replay::selected_token;
#[allow(unused_imports)]
use output_stage_test_replay::validate_weight_owner;
