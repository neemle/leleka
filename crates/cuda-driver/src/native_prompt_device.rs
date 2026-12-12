//! Original physical prompt R/PLE/GR phases. Every product holds the same
//! exclusive arena lease. No per-row payload download or history snapshot bank.
//! Runtime alone authenticates source/row/prior and commits canonical state.
use crate::original_prefill_arena::{OriginalPleSpan as P, OriginalPromptRows, OriginalPromptSpan as S};
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{
    Context, DeviceBuffer, Error, GrNativeProfile, NativeBatchWorkspace, PleBf16Mode, PleClosedWeights, Result,
    combine, ffi::BufferHandle,
};
use std::ffi::CStr;
const RESERVE: usize = 128 << 20;

/// A refusal of a prompt-device step, named on stderr when driver errors are traced.
pub(crate) fn traced<T>(site: &str, result: Result<T>) -> Result<T> {
    if let Err(error) = &result
        && crate::driver_errors_traced()
    {
        eprintln!("prompt device {site} refused: {error:?}");
    }
    result
}
mod stage_impl;
mod stage_phases;
pub use stage_impl::PromptInputStage;
const PLE_PTX: &[u8] = concat!(include_str!("ple_prompt_device.ptx"), "\0").as_bytes();
const PLE_SHA: [u8; 32] = [
    0x41, 0x2e, 0xd1, 0xdc, 0xcd, 0x1f, 0xc6, 0x2c, 0x5c, 0xf6, 0xc7, 0x50, 0xad, 0x8d, 0x2f, 0x45, 0x20, 0x5f, 0x6d,
    0x19, 0xfa, 0xfc, 0x00, 0x23, 0xd6, 0x4a, 0x33, 0xd3, 0x12, 0x95, 0x09, 0x34,
];
const PLE_ENTRIES: &[&CStr] = &[c"ple_rms", c"ple_gate", c"ple_broadcast", c"ple_conv", c"ple_history", c"ple_finite"];
const PACK_PTX: &[u8] = concat!(include_str!("ple_bf16_pack.ptx"), "\0").as_bytes();
const GR_PTX: &[u8] = concat!(include_str!("gr_prompt_device.ptx"), "\0").as_bytes();
const GR_SHA: [u8; 32] = [
    0x39, 0xc4, 0xea, 0xcc, 0x21, 0x1f, 0xa4, 0x5f, 0xe3, 0x68, 0xee, 0x50, 0x2d, 0x3d, 0x3f, 0xf2, 0x12, 0x41, 0xe6,
    0xfe, 0x24, 0xd5, 0xd1, 0x21, 0x1c, 0x6e, 0x18, 0xef, 0x0d, 0x37, 0x28, 0x70,
];
const GR_ENTRIES: &[&CStr] = &[
    c"gr_norm_rs_kernel",
    c"gr_silu_kernel",
    c"gr_mix_r_kernel",
    c"gr_write_kernel",
    c"gr_scan",
    c"gr_norm_scan",
    c"gr_silu_scan",
    c"gr_product_scan",
    c"gr_write_norm_rs_kernel",
];

pub struct OriginalPromptDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: usize,
    mode: PleBf16Mode,
    profile: GrNativeProfile,
    status: Option<DeviceBuffer<'ctx>>,
    pack: Option<KernelModule>,
    ple: Option<KernelModule>,
    gr: Option<KernelModule>,
    /// Batched input staging (`prefill_stage.cu`): the chunk's PLE rows decoded and the embedding rows broadcast.
    stage: Option<KernelModule>,
    /// Device landing area of `initialize_staged` (PLE slot indices, embedding row indices, cache updates);
    /// allocated at its first use, sized by the capacity.
    stage_scratch: Option<DeviceBuffer<'ctx>>,
    /// Which public operation the next `run` belongs to (per-command profile key only).
    profile_tag: &'static str,
    failed: bool,
}
pub struct OriginalDeviceResidual<'arena, 'loan, 'ctx> {
    lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
}
pub struct OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx> {
    residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
    gamma: &'weight DeviceBuffer<'ctx>,
    epsilon: f32,
}
pub struct OriginalDeviceGrRead<'arena, 'loan, 'ctx> {
    lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
}
/// Only a genuine driver block producer may move a read phase into this type.
/// No public constructor from host values, pointers, spans or a caller bool.
pub struct OriginalDeviceBlock<'arena, 'loan, 'ctx> {
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
}
/// Private candidate history, initialized from the authentic canonical prior
/// by runtime. Updating it never mutates the original host canonical state.
pub struct OriginalPleHistory<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    failed: bool,
}

enum C {
    Kernel {
        family: u8,
        index: usize,
        grid: u32,
        block: u32,
        args: KernelArguments,
    },
    Gemm {
        input: BufferHandle,
        weight: BufferHandle,
        output: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        alpha: f32,
        beta: f32,
    },
}
use crate::prefill_stage::fused_scans;

mod original_device_block;
mod original_ple_history;
use original_ple_history::GrNormRequest;
use original_ple_history::LaunchGeometry;
use original_ple_history::PhaseGuards;
use original_ple_history::ScanExtent;
use original_ple_history::WeightExtent;
use original_ple_history::bytes;
use original_ple_history::encode;
use original_ple_history::kernel;
use original_ple_history::scan_gr;
use original_ple_history::scan_ple;
mod original_prompt_device;
mod original_prompt_device_drop;
#[cfg(test)]
mod plan_fixtures;
