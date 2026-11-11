//! Moved out of the parent module by STRA-338: impl MmqWorkspace.

#[allow(unused_imports)]
use super::*;

#[path = "mmq_workspace/mmq_workspace_bring_up.rs"]
mod mmq_workspace_bring_up;
#[path = "mmq_workspace/mmq_workspace_gate_up_chunk_close.rs"]
mod mmq_workspace_gate_up_chunk_close;
#[path = "mmq_workspace/projection_plan.rs"]
mod projection_plan;
