//! Moved out of the parent module by STRA-338: impl OriginalMtpPrefill.

#[allow(unused_imports)]
use super::*;

#[path = "original_mtp_prefill/block_commands.rs"]
mod block_commands;
#[path = "original_mtp_prefill/kernel_commands.rs"]
mod kernel_commands;
#[path = "original_mtp_prefill/original_mtp_prefill_close.rs"]
mod original_mtp_prefill_close;
#[path = "original_mtp_prefill/projection_commands.rs"]
mod projection_commands;
#[path = "original_mtp_prefill/record_operands.rs"]
mod record_operands;
#[path = "original_mtp_prefill/record_walk.rs"]
mod record_walk;
#[path = "original_mtp_prefill/run_and_settle.rs"]
mod run_and_settle;
#[allow(unused_imports)]
use record_operands::{
    Admit, AppendBlock, Block, Call, GrBufs, KernelAt, KernelShape, PageRuns, ProjectionAddresses, ProjectionDims,
    Stage, Staged, WEIGHT_EXTENTS,
};
