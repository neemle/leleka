//! Groups the submodules `mmq_workspace_bring_up`, `mmq_workspace_gate_up_chunk_close`, `projection_plan`.
//! Split out of `resident` to keep its files under the line limit.

use super::{
    CHUNK, Context, DOWN, DeviceBuffer, Error, GATE, GROUP, HIDDEN, INPUT, Layout, MmqChunkActivation, MmqExperiment,
    MmqFormat, MmqProfile, MmqWeights, MmqWorkspace, ProjectionSlots, QueuedCommand, Result, SCRATCH, STATUS, UP,
    bytes, combine, commands, ffi, native_activation, native_integer,
};

mod mmq_workspace_bring_up;
mod mmq_workspace_gate_up_chunk_close;
mod projection_plan;
