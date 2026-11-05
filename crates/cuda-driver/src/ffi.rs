//! Private audited C ABI boundary. No host or device pointers are exported.
//! Behavior references: CUDA Driver API archive 13.0.1 context management,
//! memory management, and api-sync-behavior.html. Exact create/pointer ABI was
//! checked against the official pinned CUDA 13.0.88 cuda.h (line 25633 declares
//! cuCtxCreate_v2 with THREE arguments; line 90 maps today's cuCtxCreate alias
//! to cuCtxCreate_v4; line 274 defines the 64-bit CUdeviceptr). This header is
//! verification evidence only and is not a production dependency. Do not infer
//! a fixed export ABI from the newer alias.

use crate::{DenseFormat, Error, FixedOperation, ProjectionKind, Result, RoutedFormat};
#[path = "mmq_original_enqueue_ffi.rs"]
pub(crate) mod original_enqueue;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContextHandle(usize);
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferHandle(u64);

#[derive(Clone, Copy)]
pub(crate) struct ModuleHandle(usize);
#[derive(Clone, Copy)]
pub(crate) struct FunctionHandle(usize);

struct ArgumentStorage {
    addresses: [u64; 3],
    count: u32,
    parameters: [*mut std::ffi::c_void; 4],
}
// Convert the allocation to raw ownership BEFORE forming field pointers.
// A later move or mutable borrow of a Box must not retag/invalidate pointers
// derived from it (std::boxed unsafe-code considerations). This owner moves
// only a NonNull value; it never creates a reference to the pointed-to storage.
// Drop reconstructs the Box once, after completion or before any launch attempt.
pub(crate) struct LaunchArguments {
    storage: std::ptr::NonNull<ArgumentStorage>,
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
struct GrReadGuardStorage {
    addresses: [u64; 6],
    parameters: [*mut std::ffi::c_void; 6],
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(crate) struct GrReadGuardArguments {
    storage: std::ptr::NonNull<GrReadGuardStorage>,
}
struct MatvecStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}
// Only this NonNull owner moves. No reference/Box is recreated while the
// self-referential field pointers may be read by the native launch.
pub(crate) struct MatvecArguments {
    storage: std::ptr::NonNull<MatvecStorage>,
}

struct Q8QuantizeStorage {
    addresses: [u64; 3],
    elements: u32,
    parameters: [*mut std::ffi::c_void; 4],
}
pub(crate) struct Q8QuantizeArguments {
    storage: std::ptr::NonNull<Q8QuantizeStorage>,
}

struct Q5ProjectionStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}

struct Q6ProjectionStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}
pub(crate) struct Q6ProjectionArguments {
    storage: std::ptr::NonNull<Q6ProjectionStorage>,
}
struct ProjectionStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}
pub(crate) struct ProjectionArguments {
    storage: std::ptr::NonNull<ProjectionStorage>,
}
pub(crate) struct Q5ProjectionArguments {
    storage: std::ptr::NonNull<Q5ProjectionStorage>,
}

#[path = "mmq_ffi.rs"]
mod mmq_abi;
pub(crate) use mmq_abi::{
    Iq3NativeIntegerArguments, MmqArguments, MmqFixupArguments, MmqOriginalGatherArguments,
    MmqOriginalSwigluArguments, MmqQuantArguments, MmqResidentArguments,
};

// Closed kernel-parameter storage of the Strata-prefill GDN / native dequant modules.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gdn_native_batch_abi.rs"]
mod gdn_native_abi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(crate) use gdn_native_abi::{GdnPrefillArguments, KernelArg};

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
pub(crate) use enabled::{Api, KarArgument, KarLevelsArgs};

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Api;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod projection_tests;

// Closed byte-transport ABI, raw-owned stable storage with no self-reference retagging.
#[repr(C)]
struct QsaSelectedStorage {
    pointers: [u64; 5],
    layer: u32,
    count: u32,
    parameters: [*mut std::ffi::c_void; 7],
}
pub(crate) struct QsaSelectedArguments(std::ptr::NonNull<QsaSelectedStorage>);

struct HeadGreedyStorage {
    pointers: [u64; 2],
    parameters: [*mut std::ffi::c_void; 2],
}
pub(crate) struct HeadGreedyArguments(std::ptr::NonNull<HeadGreedyStorage>);

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_expert_stager_ffi.rs"]
pub(crate) mod original_stager;

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_file_expert_source_ffi.rs"]
pub(crate) mod original_file_source;

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "deferred_status_ffi.rs"]
pub(crate) mod deferred_status;

mod impl_contexthandle;
#[allow(unused_imports)]
use impl_contexthandle::projection_ptx;
#[cfg(any(
    test,
    all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )
))]
#[allow(unused_imports)]
use impl_contexthandle::validate_projection_ptx;
#[allow(unused_imports)]
pub(crate) use impl_contexthandle::projection_available;
#[allow(unused_imports)]
use impl_contexthandle::projection_entry;
mod impl_functionhandle;
mod impl_drop_for_q5projectionarguments;
mod impl_api;
mod impl_qsaselectedarguments;
