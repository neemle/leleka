//! The operands of the scalar draft-KV recording, the fallback of the batched producer.
use super::*;
use crate::qwen_forward::moe_weight_cache::RetainedOriginalMtpWeights;
use leleka_cuda_driver::{MtpInt8Snapshot, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy};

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

/// What the scalar draft KV is computed from: the prior ring snapshot, the retained scalar weights, the first prompt
/// row that is still missing and the scalar draft policy.
pub(in crate::qwen_forward) struct ScalarDraftKvRequest<'a, 'ctx> {
    pub(in crate::qwen_forward) prior: &'a MtpInt8Snapshot,
    pub(in crate::qwen_forward) retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    pub(in crate::qwen_forward) first_needed: usize,
    pub(in crate::qwen_forward) policy: &'a OriginalMtpScalarPolicy,
}
