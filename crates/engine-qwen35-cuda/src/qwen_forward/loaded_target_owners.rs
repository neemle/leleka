//! The freshly loaded target model and its device caches, as one value a `test_*_on_loaded` GPU phase receives.
use super::{
    dense_weight_cache::DenseWeightCache, kar_ple_cache::KarPleCache, moe_weight_cache::MoeWeightCache,
    output::OutputStage, session::QwenSession,
};
use crate::model_binding::qwen4exp_input::ModelBinding;

/// The loaded target model and every cache one on-loaded observation borrows; it exists so a phase takes one
/// argument instead of six owners that always travel together.
pub(crate) struct LoadedTargetOwners<'a, 'driver, 'o, 'p, 'k, 'd> {
    pub(crate) binding: &'a ModelBinding,
    pub(crate) session: &'a mut QwenSession<'driver>,
    pub(crate) output: &'a OutputStage<'o, 'p>,
    pub(crate) kar: &'a mut KarPleCache<'k>,
    pub(crate) moe: &'a mut MoeWeightCache<'driver>,
    pub(crate) dense: &'a DenseWeightCache<'d>,
}
