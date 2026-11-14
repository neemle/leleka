//! The operand groups the construction of `OriginalPromptExecutor` takes.
use super::{Context, PromptWeights, QwenSession};

/// The target model weights, the target session and the device context a prompt executor is built over.
pub(in crate::qwen_forward) struct ExecutorTarget<'a, 'ctx> {
    pub(in crate::qwen_forward) weights: PromptWeights<'a, 'ctx>,
    pub(in crate::qwen_forward) session: &'a mut QwenSession<'ctx>,
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
}

/// The sizes of a prompt executor: the prompt chunk capacity, the widest verifier window and whether the GR norm is
/// fused into the injection.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ExecutorSizing {
    pub(in crate::qwen_forward) capacity: usize,
    pub(in crate::qwen_forward) max_t: usize,
    pub(in crate::qwen_forward) fused: bool,
}
