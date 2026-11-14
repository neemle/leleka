//! Private fixed-symbol ABI for literal Original MTP ring/tail assets.
//! No arbitrary entry, public pointer, or stream ownership escapes this module.
use crate::{Error, Result, combine};
use std::ffi::{CStr, c_void};
pub(crate) enum Arg {
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
}
pub(crate) struct Arguments {
    values: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
/// Grid and block shape of one kernel launch.
#[derive(Clone, Copy)]
pub(crate) struct LaunchDims {
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
}
/// Grid, block and dynamic shared memory of one launch.
#[derive(Clone, Copy)]
pub(crate) struct LaunchShape {
    pub(crate) dims: LaunchDims,
    pub(crate) shared: u32,
}
impl LaunchShape {
    /// The shape of a launch of `grid` blocks of `block` threads with `shared` bytes of dynamic shared memory.
    pub(crate) const fn new(grid: [u32; 3], block: [u32; 3], shared: u32) -> Self {
        Self { dims: LaunchDims { grid, block }, shared }
    }
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "mtp_original_int8_ffi/driver_backed.rs"]
mod driver_backed;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use driver_backed::Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Module;

const HOST_BYTES: usize = 276_825_088; // Original payload + four256B cursor alignment allowances.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "mtp_original_int8_ffi/host_enabled.rs"]
mod host_enabled;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use host_enabled::MappedOwner;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct MappedOwner;

#[path = "mtp_original_int8_ffi/arguments.rs"]
mod arguments;
