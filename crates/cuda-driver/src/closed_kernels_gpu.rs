//! Closed CUDA programs for the short-context FlashAttention, the legacy S-form GEMVs and the arena poison fill.
//! Linux 64-bit + `cuda-driver` only; the pure half (pins, entry signatures, argument slots, operand sizes) is
//! `closed_kernels`, the planners and admission rules are `native_flash_attn`, `s_gemv_legacy` and `device_arena`.
//!
//! Contract, in the style of the neighbouring closed programs:
//! - a program only opens when its PTX matches a Root-frozen pin; with the shipped zero pins the first use fails
//!   closed before any driver call, and nothing in the engine selects these programs by default;
//! - the module is loaded once by [`ClosedKernels::open`] and unloaded by [`ClosedKernels::close`];
//! - callers pass only admitted buffers (same context, whole-allocation extents of at least the size the geometry
//!   implies, 16-byte aligned, no overlap with anything a launch writes); entry names and argument layouts are the
//!   fixed tables of `closed_kernels`, cross-checked there against the `.cu` text;
//! - every attempted launch sequence is drained with exactly ONE `cuCtxSynchronize`; an uncertain completion
//!   poisons the context and leaks the raw-owned argument tables.
//!
//! The one change to the shared FFI for these programs is `Api::launch_closed` (a block shape of up to three
//! dimensions was already supported by the KAR launcher this builds on; the S-form split GEMVs also need dynamic
//! shared memory for their reduction tree).
//!
//! STATUS: compiled only by `cargo check --target x86_64-unknown-linux-gnu`. No PTX exists yet and no GPU run has
//! happened; the `#[ignore]`d smokes are in `closed_kernels_gpu_smoke.rs`.

use crate::{
    Context, DeviceBuffer, Error,
    closed_kernels::{
        FLASH_SHORT, POISON_F32, Program, Role, Slot, admit, conforms, flash_bytes, flash_slots, poison_slots,
        s_gemv_entry_index, s_gemv_slots, s_operand_bytes,
    },
    combine, device_arena,
    experimental::{ExperimentalError, Result, invalid},
    ffi, native_flash_attn as flash,
    s_gemv_legacy::{Plan, SForm},
};
use std::rc::Rc;

type DriverResult<T> = std::result::Result<T, Error>;

/// The opened program of one context.
pub struct ClosedKernels<'c> {
    context: &'c Context<'c>,
    program: Program,
    module: ffi::ModuleHandle,
    functions: Vec<ffi::FunctionHandle>,
}

/// A buffer offered for the pointer slots of a role.
struct Operand<'a, 'b> {
    role: Role,
    buffer: &'a DeviceBuffer<'b>,
    min: u64,
    /// Bytes from the start of the allocation.
    offset: u64,
    writes: bool,
}

#[derive(Clone, Copy)]
struct Admitted {
    handle: ffi::BufferHandle,
    bytes: usize,
    writes: bool,
}

/// Grid, block and dynamic shared memory of one launch.
#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) shared: u32,
}

/// The buffers of one short FlashAttention step: `q`, `k`, `v`, the device `step` record, the optional mask, `out` and
/// `status`.
pub struct FlashStepBuffers<'a, 'b> {
    pub q: &'a DeviceBuffer<'b>,
    pub k: &'a DeviceBuffer<'b>,
    pub v: &'a DeviceBuffer<'b>,
    pub step: &'a DeviceBuffer<'b>,
    pub mask: Option<&'a DeviceBuffer<'b>>,
    pub out: &'a mut DeviceBuffer<'b>,
    pub status: &'a mut DeviceBuffer<'b>,
}

/// The input and output widths of an S-form GEMV.
#[derive(Clone, Copy)]
pub struct SGemvDims {
    pub n_in: i64,
    pub n_out: i64,
}

/// The buffers of an S-form GEMV: activation `x`, packed `codes`, `scales`, the optional `offset` and the output `y`.
pub struct SGemvBuffers<'a, 'b> {
    pub x: &'a DeviceBuffer<'b>,
    pub codes: &'a DeviceBuffer<'b>,
    pub scales: &'a DeviceBuffer<'b>,
    pub offset: Option<&'a DeviceBuffer<'b>>,
    pub y: &'a mut DeviceBuffer<'b>,
}

struct Launch {
    function: ffi::FunctionHandle,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    args: ffi::KarLevelsArgs,
}

mod failure_fn;
#[allow(unused_imports)]
use failure_fn::failure;
mod impl_closedkernels;
