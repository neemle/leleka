//! The inputs of one forward step, grouped by meaning: what is forwarded, which caches serve it, what it is for.

#[cfg(test)]
use super::OutputStage;
use super::{DenseWeightCache, KarPleCache, ModelBinding, MoeWeightCache, Position, TokenId};

/// What one forward step runs: the model binding and the token at its position.
#[derive(Clone, Copy)]
pub(crate) struct StepRequest<'a> {
    pub(crate) binding: &'a ModelBinding,
    pub(crate) token: TokenId,
    pub(crate) position: Position,
}

/// The weight caches one forward step reads and fills. An absent cache selects the uncached path of that provider.
pub(crate) struct StepCaches<'a, 'kar, 'moe, 'dense> {
    pub(crate) kar: Option<&'a mut KarPleCache<'kar>>,
    pub(crate) moe: Option<&'a mut MoeWeightCache<'moe>>,
    pub(crate) dense: Option<&'a DenseWeightCache<'dense>>,
}

/// What a forward step is for: it decides whether the pre-output streams are retained and the output head is read.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepPurpose {
    /// A complete greedy step: the predicted token is published, nothing is retained for MTP.
    Greedy,
    /// A complete step whose pre-output four-stream residual is retained as the MTP target product.
    MtpTarget,
    /// A known-next prefill step: the streams are retained and no token is predicted.
    MtpPrefill,
}

impl StepPurpose {
    /// Whether the four-stream residual is copied out for the MTP draft.
    pub(crate) fn retains_streams(self) -> bool {
        self != Self::Greedy
    }

    /// Whether the step stops before the output head.
    pub(crate) fn is_prefill_only(self) -> bool {
        self == Self::MtpPrefill
    }
}

/// The three weight caches a test borrows from its loaded owners; unlike `StepCaches` every cache is present.
#[cfg(test)]
pub(crate) struct LoadedCaches<'a, 'kar, 'moe, 'dense> {
    pub(crate) kar: &'a mut KarPleCache<'kar>,
    pub(crate) moe: &'a mut MoeWeightCache<'moe>,
    pub(crate) dense: &'a DenseWeightCache<'dense>,
}

#[cfg(test)]
impl<'kar, 'moe, 'dense> LoadedCaches<'_, 'kar, 'moe, 'dense> {
    /// The same caches as the optional set one forward step takes, reborrowed for one step.
    pub(crate) fn step_caches(&mut self) -> StepCaches<'_, 'kar, 'moe, 'dense> {
        StepCaches { kar: Some(&mut *self.kar), moe: Some(&mut *self.moe), dense: Some(self.dense) }
    }
}

/// The output head and the weight caches a loaded proof borrows from the owners that outlive it.
#[cfg(test)]
pub(crate) struct LoadedOwners<'a, 'out, 'driver, 'kar, 'moe, 'dense> {
    pub(crate) output: &'a OutputStage<'out, 'driver>,
    pub(crate) caches: LoadedCaches<'a, 'kar, 'moe, 'dense>,
}
