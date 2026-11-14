//! Groups the submodules `mmq_workspace_bring_up`, `mmq_workspace_gate_up_chunk_close`, `projection_plan`.
//! Split out of `resident` to keep its files under the line limit.

use super::{
    CHUNK, Context, DOWN, DeviceBuffer, Error, GATE, GROUP, HIDDEN, INPUT, Layout, MmqChunkActivation, MmqExperiment,
    MmqFormat, MmqProfile, MmqWeights, MmqWorkspace, ProjectionSlots, QueuedCommand, Result, SCRATCH, STATUS, UP,
    bytes, combine, commands, ffi, native_activation, native_integer,
};

#[path = "mmq_workspace/mmq_workspace_bring_up.rs"]
mod mmq_workspace_bring_up;
#[path = "mmq_workspace/mmq_workspace_gate_up_chunk_close.rs"]
mod mmq_workspace_gate_up_chunk_close;
#[path = "mmq_workspace/projection_plan.rs"]
mod projection_plan;
