//! Moved out of the parent module by STRA-338: impl QsaPromptKv.

#[allow(unused_imports)]
use super::*;

/// The stage one bounded append runs on and the snapshot it extends.
pub(super) struct StagedAppend<'a, 'ctx> {
    stage: &'a mut QsaPromptStage<'ctx>,
    prior: &'a QsaKvSnapshot,
}

mod append_phases;
mod impl_qsapromptkv_2;
mod impl_qsapromptkv_2_2;
