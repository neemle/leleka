//! Module root of the resident MmqWorkspace: shared imports for its bring-up, gate/up chunk and projection-plan
//! files, each of which owns one phase of the workspace lifecycle.

use super::{
    CHUNK, Context, DOWN, DeviceBuffer, Error, GATE, GROUP, HIDDEN, INPUT, Layout, MmqChunkActivation, MmqExperiment,
    MmqFormat, MmqProfile, MmqWeights, MmqWorkspace, ProjectionSlots, QueuedCommand, Result, SCRATCH, STATUS, UP,
    bytes, combine, commands, ffi, native_activation, native_integer,
};

mod mmq_workspace_bring_up;
mod mmq_workspace_gate_up_chunk_close;
mod projection_plan;
