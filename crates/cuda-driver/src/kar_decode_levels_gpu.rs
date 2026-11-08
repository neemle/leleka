//! Closed CUDA program for KAR NESTED level decode (levels 2..=5), the plain
//! F32 row multiply that follows it, and a SwiGLU for routed-expert FFNs.
//! Linux 64-bit + `cuda-driver` only.
//!
//! Contract, in the style of the neighbouring closed programs:
//! - the PTX is a compiled-in asset that must match a Root-frozen pin; with the
//!   shipped zero pin the first use fails closed before any driver call;
//! - the module is loaded once per context and cached like every other fixed
//!   kernel (`Context::close` unloads it);
//! - callers pass only admitted buffers and a validated geometry; entry names,
//!   block size and argument layout are fixed constants;
//! - every attempted launch sequence is drained with exactly ONE
//!   `cuCtxSynchronize`; an uncertain completion poisons the context and leaks
//!   the raw-owned argument tables (never freed while the device may read them);
//! - device status bits (bad argument, non-finite scale/book, non-finite
//!   product) and a host finite scan both gate every returned value.
//!
//! STATUS: compiled only by `cargo check --target x86_64-unknown-linux-gnu`.
//! No PTX exists yet and no GPU run has happened; see
//! `docs/experiments/2026-10-14-kar-levels-gpu-port.md`.

use crate::{
    Context, DeviceBuffer, Error, combine, ffi,
    kar_decode_levels::{
        BLOCK_THREADS, DecodeGeometry, ENTRY_DECODE, ENTRY_MULTIPLY, ENTRY_SWIGLU, ExpertShape, KAR_DECODE_LEVELS_PIN,
        KAR_DECODE_LEVELS_PTX, KarDecodeError, KarLevelsKernels, MultiplyGeometry, Result, STATUS_BYTES, admit_ptx,
        check_status,
    },
};
use std::rc::Rc;

type DriverResult<T> = std::result::Result<T, Error>;

/// A handle to the context's cached KAR level-decode program.
pub struct KarDecodeLevels<'c> {
    context: &'c Context<'c>,
    kernels: KarLevelsKernels,
}

struct Admitted {
    handle: ffi::BufferHandle,
    bytes: usize,
}

/// The admitted weights window, input, output and status word of one multiply launch.
struct MultiplyOperands<'a> {
    weights: &'a Admitted,
    input: &'a Admitted,
    output: &'a Admitted,
    status: &'a Admitted,
}

/// The device buffers of one decode-then-multiply: the staged packet, the weights window it decodes into, the input,
/// the output and the status word.
pub struct DecodeMultiplyBuffers<'a, 'b> {
    pub packet: &'a DeviceBuffer<'b>,
    pub weights: &'a mut DeviceBuffer<'b>,
    pub input: &'a DeviceBuffer<'b>,
    pub output: &'a mut DeviceBuffer<'b>,
    pub status: &'a mut DeviceBuffer<'b>,
}

type Launch = (ffi::FunctionHandle, [u32; 3], [u32; 3], ffi::KarLevelsArgs);

/// One expert matrix: its decode window, its multiply shape and its staged
/// packet bytes (exactly `geometry.packet_len()`).
pub struct KarMatrix<'a> {
    pub geometry: DecodeGeometry,
    pub shape: MultiplyGeometry,
    pub packet: &'a [u8],
}

mod expert_mlp;
mod f32_bytes_fn;
mod impl_context;
mod impl_kardecodelevels;
#[allow(unused_imports)]
use f32_bytes_fn::download;
#[allow(unused_imports)]
use f32_bytes_fn::f32_bytes;
#[allow(unused_imports)]
use f32_bytes_fn::failure;
#[allow(unused_imports)]
use f32_bytes_fn::finite_f32;
#[allow(unused_imports)]
use f32_bytes_fn::release_all;
