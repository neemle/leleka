//! The operand groups of the GR batch and micro-window operations.
use super::{Context, DenseWeightCache, DetachedGrRead, ModelBinding, TokenLayer};

/// The model binding, the dense weight cache and the device context one GR batch operation is valid in; they
/// always travel together.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct GrBatchScope<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) cache: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
}

/// One micro-bank row whose attention block is prepared for publication: the row index, its detached read, the
/// computed block and the token-layer identity the block must carry.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct MicroBlockRequest<'a> {
    pub(in crate::qwen_forward) index: usize,
    pub(in crate::qwen_forward) read: &'a DetachedGrRead,
    pub(in crate::qwen_forward) block: &'a [f32],
    pub(in crate::qwen_forward) identity: TokenLayer,
}
