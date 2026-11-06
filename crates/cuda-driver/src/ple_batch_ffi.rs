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

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod enabled;
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use enabled::{Blas, KernelModule};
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

mod impl_kernelarguments;
