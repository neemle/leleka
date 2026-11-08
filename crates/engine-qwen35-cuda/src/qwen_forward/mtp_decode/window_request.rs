//! What one MTP window runs on and for: the request to verify and the target owners that serve it.

use super::{
    DenseWeightCache, KarPleCache, ModelBinding, MoeWeightCache, MtpWindowSpec, OutputStage, QwenSession,
    TargetStepProduct,
};
use crate::qwen_forward::contract::TokenId;

/// One MTP window to verify: the model, the authoritative target product it extends and its depth, remaining and
/// EOS bounds.
pub(crate) struct MtpWindowRequest<'a> {
    pub(crate) binding: &'a ModelBinding,
    pub(crate) source: TargetStepProduct,
    pub(crate) spec: MtpWindowSpec,
}

/// The target session and the device owners one MTP window reads and fills: output head, KAR PLE cache, MoE weight
/// cache and dense weight cache.
pub(crate) struct WindowOwners<'a, 'driver, 'out, 'head, 'kar, 'dense> {
    pub(crate) target: &'a mut QwenSession<'driver>,
    pub(crate) output: &'a OutputStage<'out, 'head>,
    pub(crate) kar_cache: Option<&'a mut KarPleCache<'kar>>,
    pub(crate) cache: &'a mut MoeWeightCache<'driver>,
    pub(crate) dense_cache: &'a DenseWeightCache<'dense>,
}

/// The output head and the MoE weight cache one full draft step, head included, reads.
pub(crate) struct DraftHeadOwners<'a, 'out, 'head, 'moe> {
    pub(crate) output: &'a OutputStage<'out, 'head>,
    pub(crate) cache: &'a MoeWeightCache<'moe>,
}

/// A known-next prompt edge: the target product the draft is warmed from and the authoritative token that follows it.
pub(crate) struct KnownNextEdge<'a, Source> {
    pub(crate) source: &'a Source,
    pub(crate) known_next: TokenId,
}
