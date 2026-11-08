//! Moved out of the parent module by STRA-338: impl OriginalMtpPrefill.

#[allow(unused_imports)]
use super::*;

#[path = "impl_originalmtpprefill/block_commands.rs"]
mod block_commands;
#[path = "impl_originalmtpprefill/impl_originalmtpprefill_5.rs"]
mod impl_originalmtpprefill_5;
#[path = "impl_originalmtpprefill/kernel_commands.rs"]
mod kernel_commands;
#[path = "impl_originalmtpprefill/projection_commands.rs"]
mod projection_commands;
#[path = "impl_originalmtpprefill/record_operands.rs"]
mod record_operands;
#[path = "impl_originalmtpprefill/record_walk.rs"]
mod record_walk;
#[path = "impl_originalmtpprefill/run_and_settle.rs"]
mod run_and_settle;
#[allow(unused_imports)]
use record_operands::{
    Admit, AppendBlock, Block, Call, GrBufs, KernelAt, KernelShape, PageRuns, ProjectionAddresses, ProjectionDims,
    RecordRun, Stage, Staged, WEIGHT_EXTENTS,
};
