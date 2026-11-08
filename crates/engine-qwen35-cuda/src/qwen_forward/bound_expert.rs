//! The expert a projection, a cache fill or a loan refers to.
use crate::model_binding::qwen4exp_input::{ModelBinding, MoeExpertSelection, MoeExpertWeights};

/// One expert (a routed slot or the shared expert) of validated expert weights, under the binding that admitted
/// them. The three always travel together: weights are only meaningful for their binding, and the selection says
/// which expert of those weights is meant.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct BoundExpert<'a> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) weights: &'a MoeExpertWeights,
    pub(in crate::qwen_forward) selection: MoeExpertSelection,
}
