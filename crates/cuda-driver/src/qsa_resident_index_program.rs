//! Same literal index program over real resident image; no prior upload,
//! host final image, raw FP16 round, or selected-ID payload readback.
use super::{
    A, ArenaRows, Arguments, CAP, CurrentGuard, DeviceBuffer, Error, IndexProgramSpans, Launch, NativeBatchWorkspace,
    QsaPromptIndexWorkspace, Result, combine, ffi, max_blocks,
};

#[path = "qsa_resident_index_program/arena_plan.rs"]
mod arena_plan;
#[path = "qsa_resident_index_program/prefix_replay.rs"]
mod prefix_replay;
#[path = "qsa_resident_index_program/qsa_prompt_index_workspace.rs"]
mod qsa_prompt_index_workspace;
#[allow(unused_imports)]
use arena_plan::{ArenaCall, ArenaIo, ArenaPlan, LateLaunch, LateQueue};
pub(super) use prefix_replay::ReplayKeySpans;
#[allow(unused_imports)]
use prefix_replay::launch_label;
