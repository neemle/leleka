//! Same literal index program over real resident image; no prior upload,
//! host final image, raw FP16 round, or selected-ID payload readback.
use super::{
    A, ArenaRows, Arguments, CAP, CurrentGuard, DeviceBuffer, Error, IndexProgramSpans, Launch, NativeBatchWorkspace,
    QsaPromptIndexWorkspace, Result, combine, ffi, max_blocks,
};

mod arena_plan;
mod prefix_replay;
mod qsa_prompt_index_workspace;
use arena_plan::{ArenaCall, ArenaIo, ArenaPlan, LateQueue};
pub(super) use prefix_replay::ReplayKeySpans;
use prefix_replay::launch_label;
