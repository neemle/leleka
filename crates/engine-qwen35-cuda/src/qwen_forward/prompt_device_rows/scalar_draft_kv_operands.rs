//! The operands of the scalar draft-KV recording, the fallback of the batched producer.
use super::{DenseWeightCache, ModelBinding, OriginalPromptTxn, PromptDeviceFinal, TokenId};
use crate::qwen_forward::moe_weight_cache::RetainedOriginalMtpWeights;
use leleka_cuda_driver::ScalarDraftKvSources;

/// The binding, the dense cache, the retained MTP weights and the prompt transaction with its final row that the
/// scalar draft KV of a finished prompt is checked against and derived from; `last_next` is the prompt's known next
/// token.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ScalarPromptSources<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) dense: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) mtp: &'a RetainedOriginalMtpWeights<'ctx>,
    pub(in crate::qwen_forward) txn: &'a OriginalPromptTxn<'a, 'ctx>,
    pub(in crate::qwen_forward) preview: &'a PromptDeviceFinal,
    pub(in crate::qwen_forward) last_next: TokenId,
}

/// What the scalar draft KV is computed from (the driver's prior snapshot, retained weights and policy) and the first
/// prompt row that is still missing.
pub(in crate::qwen_forward) struct ScalarDraftKvRequest<'a, 'ctx> {
    pub(in crate::qwen_forward) sources: ScalarDraftKvSources<'a, 'ctx>,
    pub(in crate::qwen_forward) first_needed: usize,
}
