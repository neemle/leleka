//! The host-side lists a `Context` keeps for the verify-window modules and the deferred buffer frees.

use super::{Rc, RefCell, ffi};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use super::original_verify;

/// Lists that live and die with the context: both start empty.
#[derive(Default)]
pub(crate) struct Retained {
    /// Sealed verify-window modules loaded under this context, shared by every verifier bank created later
    /// (the serve path assembles one per request) and unloaded with the context.
    pub(crate) window_modules: RefCell<Vec<(&'static str, Rc<original_verify::abi::Module>, Vec<&'static str>)>>,
    /// Buffers released while a prompt chunk's expert copies are in flight (cuMemFree synchronizes the whole
    /// device and would wait for every queued copy): freed by `flush_deferred_frees`. They stay charged.
    pub(crate) deferred_frees: RefCell<Vec<(ffi::BufferHandle, usize)>>,
}
