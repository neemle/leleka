//! Private CUDA Driver ABI, matching Original runtime stream/event/graph calls.
use crate::{Error, Result};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod platform;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use platform::Api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Api;

mod api;
