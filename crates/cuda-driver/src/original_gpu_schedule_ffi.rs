//! Private CUDA Driver ABI, matching Original runtime stream/event/graph calls.
use crate::{Error, Result};
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_gpu_schedule_ffi/platform.rs"]
mod platform;
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use platform::Api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Api;

#[path = "original_gpu_schedule_ffi/impl_api.rs"]
mod impl_api;
