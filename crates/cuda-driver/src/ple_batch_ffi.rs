//! Optional private original-prefill ABI, shared only by closed whole-owner producers.
//! CUDA12.x/cuBLAS12 GemmEx constants mirror imported prefill/gemm.cu.
use crate::{Error, Result, combine, ffi::BufferHandle};
use std::ffi::CStr;

pub(crate) enum BatchArg {
    Address(BufferHandle),
    NullAddress,
    I32(i32),
    I64(i64),
    U32(u32),
    F32(f32),
}
pub(crate) struct KernelArguments {
    values: Box<[BatchArg]>,
    null: u64,
    pointers: Vec<*mut std::ffi::c_void>,
    addresses: Vec<u64>,
}
#[derive(Clone, Copy)]
pub(crate) enum InputType {
    Bf16,
    F16,
}
/// The three device operands of one 16-bit GEMM `y = x * w^T`: activations, weight matrix and F32 output.
#[derive(Clone, Copy)]
pub(crate) struct GemmOperands {
    pub(crate) x: BufferHandle,
    pub(crate) w: BufferHandle,
    pub(crate) y: BufferHandle,
}
/// Tokens, output columns and depth of a GEMM: `y[tokens][outputs] = x[tokens][depth] * w[outputs][depth]^T`.
#[derive(Clone, Copy)]
pub(crate) struct GemmDims {
    pub(crate) tokens: i32,
    pub(crate) outputs: i32,
    pub(crate) depth: i32,
}
/// The scalars of `y = alpha * x * w^T + beta * y`; the admitted shapes accept only `alpha == 1`.
#[derive(Clone, Copy)]
pub(crate) struct GemmScalars<'a> {
    pub(crate) alpha: &'a f32,
    pub(crate) beta: &'a f32,
}
/// Element format and output placement of a GDN GEMM: BF16 or F16 inputs, the output row stride in F32 words and the
/// offset of the first output word.
#[derive(Clone, Copy)]
pub(crate) struct GdnGemmLayout {
    pub(crate) is_bf16: bool,
    pub(crate) ldy: i32,
    pub(crate) y_offset: usize,
}
/// Grid, block and stream of a one-dimensional kernel launch.
#[derive(Clone, Copy)]
pub(crate) struct LinearLaunch {
    pub(crate) grid: u32,
    pub(crate) block: u32,
    pub(crate) stream: usize,
}
impl LinearLaunch {
    /// A launch of `grid` blocks of `block` threads on `stream`.
    pub(crate) const fn new(grid: u32, block: u32, stream: usize) -> Self {
        Self { grid, block, stream }
    }
}
/// What a kernel module's host code needs to know about the current device: compute capability major, multiprocessor
/// count and the opt-in limit of dynamic shared memory a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceGeometry {
    pub(crate) cc_major: u32,
    pub(crate) multiprocessors: u32,
    pub(crate) shared_optin: u32,
}
/// The grid `[x, y]`, `block` threads, cluster width and dynamic shared memory of one cluster launch.
#[derive(Clone, Copy)]
#[cfg(test)]
pub(crate) struct ClusterShape {
    pub(crate) grid: [u32; 2],
    pub(crate) block: u32,
    pub(crate) cluster_x: u32,
    pub(crate) smem: u32,
}
#[cfg(test)]
impl ClusterShape {
    /// A cluster launch of `grid` blocks of `block` threads in clusters of `cluster_x` with `smem` shared bytes.
    pub(crate) const fn new(grid: [u32; 2], block: u32, cluster_x: u32, smem: u32) -> Self {
        Self { grid, block, cluster_x, smem }
    }
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod driver_backed;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use driver_backed::{Blas, KernelModule};
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Blas;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct KernelModule;

mod kernel_arguments;
