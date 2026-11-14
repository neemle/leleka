//! Small carrier type of an append: the stage one bounded K/V append runs on and the prior snapshot it extends;
//! the append logic is in the submodules.

use super::{
    Arg, Arguments, CompletedQsaKvAppend, Context, DeviceBuffer, Error, LaunchGeometry, MappedAllocation,
    NativeBatchWorkspace, Origin, PAGE, Page, PoolAddresses, Pools, QsaKvInputs, QsaKvOwnerId, QsaKvSnapshot,
    QsaPromptKv, QsaPromptStage, RESERVE, Rc, Resolver, Result, SelectedRows, Snapshot, admit, checked, combine,
    geometry, offsets, read_range, resident_runs, stage_runs,
};

/// The stage one bounded append runs on and the snapshot it extends.
pub(super) struct StagedAppend<'a, 'ctx> {
    stage: &'a mut QsaPromptStage<'ctx>,
    prior: &'a QsaKvSnapshot,
}

mod append_phases;
mod qsa_prompt_kv_append_bounded_close;
mod qsa_prompt_kv_bring_up;
