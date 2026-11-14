//! The GR micro-batch read: retained row banks and a program of GR kernels with finite scans; the submodules split
//! it into opening, the per-row read launch and the residual inject.

use super::{
    Arguments, Context, DeviceBuffer, Error, FixedKernel, GrMicroValues, GrMicrobatchRead, OPS, Operation, RESERVE,
    Result, SIZES, STAGES, checked_row, combine, decode, encode, ffi, qwen_ffi, ranges_layout, registered,
};

mod gr_microbatch_read_inject;
mod gr_microbatch_read_open;
mod micro_stage_launch;
