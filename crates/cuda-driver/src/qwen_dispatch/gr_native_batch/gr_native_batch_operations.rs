//! The files that implement the operations of one type, one responsibility each: native command drain, GEMM launch and
//! inject.
//! One impl split over these files so that each stays under the line limit.

use super::{
    A, BYTES, Blas, Context, CurrentGuard, DeviceBuffer, ENTRIES, Error, GrNativeBatch, GrNativeProfile,
    KernelArguments, KernelModule, NativeBatchWorkspace, PTX, RESERVE, Result, STAGES, combine, decode, encode, ffi,
};

mod native_command_drain;
mod native_gemm_launch;
mod native_inject;
