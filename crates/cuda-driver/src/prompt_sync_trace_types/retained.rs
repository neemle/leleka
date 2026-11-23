//! What a `Context` keeps for itself: the verify-window modules, the deferred buffer frees and the resident KV window
//! its streamed QSA owners are sized from.

use super::{Cell, Rc, RefCell, ffi};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use super::original_verify;

/// State that lives and dies with the context: the lists start empty, the KV window unset.
#[derive(Default)]
pub(crate) struct Retained {
    /// Sealed verify-window modules loaded under this context, shared by every verifier bank created later
    /// (the serve path assembles one per request) and unloaded with the context.
    pub(crate) window_modules: RefCell<Vec<(&'static str, Rc<original_verify::abi::Module>, Vec<&'static str>)>>,
    /// Buffers released while a prompt chunk's expert copies are in flight (cuMemFree synchronizes the whole
    /// device and would wait for every queued copy): freed by `flush_deferred_frees`. They stay charged.
    pub(crate) deferred_frees: RefCell<Vec<(ffi::BufferHandle, usize)>>,
    /// The resident KV window of this context's streamed QSA owners, in cells; `None` keeps the default window.
    pub(crate) kv_resident: Cell<Option<usize>>,
}
