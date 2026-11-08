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

impl<'a> BoundExpert<'a> {
    /// The routed expert in `slot` of the weights admitted under `binding`.
    pub(in crate::qwen_forward) fn routed(
        binding: &'a ModelBinding,
        weights: &'a MoeExpertWeights,
        slot: usize,
    ) -> Self {
        Self { binding, weights, selection: MoeExpertSelection::Routed { slot } }
    }
}
