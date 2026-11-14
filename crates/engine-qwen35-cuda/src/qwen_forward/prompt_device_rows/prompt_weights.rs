//! The two model-wide owners every prompt row phase is validated against.
use super::{DenseWeightCache, ModelBinding};

/// The model binding and the dense weight cache a prompt phase validates its rows against and reads its weights
/// from; they always travel together, so a phase takes this one value instead of two parameters.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptWeights<'w, 'ctx> {
    pub(in crate::qwen_forward) binding: &'w ModelBinding,
    pub(in crate::qwen_forward) dense: &'w DenseWeightCache<'ctx>,
}

impl<'w, 'ctx> PromptWeights<'w, 'ctx> {
    /// The weights of one loaded model: its binding and the dense cache built for it.
    #[inline]
    pub(in crate::qwen_forward) fn new(binding: &'w ModelBinding, dense: &'w DenseWeightCache<'ctx>) -> Self {
        Self { binding, dense }
    }
}
