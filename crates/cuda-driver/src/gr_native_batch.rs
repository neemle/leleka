//! Explicit Original Strata whole-T GR norm/BF16 GEMM/mix/write owner.
//! No MMVF substitution and no env inference. Root-sealed asset required.
use super::{Context, DeviceBuffer, Error, Result, combine, ffi};
use crate::ple_batch_ffi::{BatchArg as A, Blas, KernelArguments, KernelModule};
use crate::{CurrentGuard, NativeBatchWorkspace};
use std::ffi::CStr;

const PTX: &[u8] = concat!(include_str!("gr_native_batch.ptx"), "\0").as_bytes();
const ENTRIES: &[&CStr] = &[
    c"gr_norm_rs_kernel",
    c"gr_silu_kernel",
    c"gr_mix_r_kernel",
    c"gr_write_kernel",
    c"gr_scan",
    c"gr_norm_scan",
    c"gr_silu_scan",
    c"gr_product_scan",
];
// Every active span is a whole owner; optional low operands have genuine
// storage but are passed as NULL in HighOnly to preserve Original arithmetic.
const BYTES: [usize; 15] = [40960, 16, 20480, 20480, 1280, 640, 640, 40960, 10240, 5120, 5120, 5120, 16, 10240, 32];
const RESERVE: usize = 128 * 1024 * 1024;
const STAGES: [&str; 7] = [
    "GR native norm",
    "GR native down",
    "GR native silu",
    "GR native up",
    "GR native products",
    "GR native mixed",
    "GR native inject",
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrNativeProfile {
    HighOnly,
    HighAndLow,
}

pub struct GrNativeBatch<'ctx> {
    context: &'ctx Context<'ctx>,
    tokens: usize,
    profile: GrNativeProfile,
    buffers: [Option<DeviceBuffer<'ctx>>; 15],
    module: Option<KernelModule>,
    scalars: Option<Box<[f32; 3]>>,
    phase: u8,
    failed: bool,
}

#[path = "gr_native_batch/context.rs"]
mod context;
#[allow(unused_imports)]
use context::decode;
#[allow(unused_imports)]
use context::encode;
#[path = "gr_native_batch/gr_native_batch_drop.rs"]
mod gr_native_batch_drop;
#[path = "gr_native_batch/gr_native_batch_operations.rs"]
mod gr_native_batch_operations;
