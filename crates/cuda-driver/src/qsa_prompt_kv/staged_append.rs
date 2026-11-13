//! Defines `StagedAppend`.
//! Split out of `qsa_prompt_kv` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

/// The stage one bounded append runs on and the snapshot it extends.
pub(super) struct StagedAppend<'a, 'ctx> {
    stage: &'a mut QsaPromptStage<'ctx>,
    prior: &'a QsaKvSnapshot,
}

mod append_phases;
mod qsa_prompt_kv_append_bounded_close;
mod qsa_prompt_kv_bring_up;
