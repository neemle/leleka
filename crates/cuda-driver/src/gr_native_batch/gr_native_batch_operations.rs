//! The files that implement the operations of one type, one responsibility each: native command drain, GEMM launch and
//! inject.
//! One impl split over these files so that each stays under the line limit.

use super::{
    A, BYTES, Blas, Context, CurrentGuard, DeviceBuffer, ENTRIES, Error, GrNativeBatch, GrNativeProfile,
    KernelArguments, KernelModule, NativeBatchWorkspace, PTX, RESERVE, Result, STAGES, combine, decode, encode, ffi,
};

#[path = "gr_native_batch_operations/native_command_drain.rs"]
mod native_command_drain;
#[path = "gr_native_batch_operations/native_gemm_launch.rs"]
mod native_gemm_launch;
#[path = "gr_native_batch_operations/native_inject.rs"]
mod native_inject;
