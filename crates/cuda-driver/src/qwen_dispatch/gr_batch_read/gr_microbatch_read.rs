//! Groups the submodules `gr_microbatch_read_inject`, `gr_microbatch_read_open`, `micro_stage_launch`.
//! Split out of `gr_batch_read` to keep its files under the line limit.

use super::{
    Arguments, Context, DeviceBuffer, Error, FixedKernel, GrMicroValues, GrMicrobatchRead, OPS, Operation, RESERVE,
    Result, SIZES, STAGES, checked_row, combine, decode, encode, ffi, qwen_ffi, ranges_layout, registered,
};

mod gr_microbatch_read_inject;
mod gr_microbatch_read_open;
mod micro_stage_launch;
