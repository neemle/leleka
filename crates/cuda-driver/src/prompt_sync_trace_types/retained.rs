//! What a `Context` keeps for itself: the verify-window modules, the deferred buffer frees and the resident KV window
//! its streamed QSA owners are sized from.

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use super::original_verify;
use super::{Cell, Rc, RefCell, ffi};
use crate::vram_ledger::Ledger;
use leleka_cuda_model::serving_context::ServingContext;

/// State that lives and dies with the context: its serving context, the lists (empty at the start) and the KV window
/// (unset at the start).
pub(crate) struct Retained {
    /// The serving context this context was created for: the cell count every context-linear buffer is sized
    /// from and the RoPE constants of the rotating kernels. Fixed for the life of the context.
    pub(crate) serving: ServingContext,
    /// Sealed verify-window modules loaded under this context, shared by every verifier bank created later
    /// (the serve path assembles one per request) and unloaded with the context.
    pub(crate) window_modules: RefCell<Vec<(&'static str, Rc<original_verify::abi::Module>, Vec<&'static str>)>>,
    /// Buffers released while a prompt chunk's expert copies are in flight (cuMemFree synchronizes the whole
    /// device and would wait for every queued copy): freed by `flush_deferred_frees`. They stay charged.
    pub(crate) deferred_frees: RefCell<Vec<(ffi::BufferHandle, usize)>>,
    /// The resident KV window of this context's streamed QSA owners, in cells; `None` keeps the default window.
    pub(crate) kv_resident: Cell<Option<usize>>,
    /// The device allocations of this context by call site (`LELEKA_VRAM_LEDGER=1`; empty while it is off).
    pub(crate) vram_ledger: RefCell<Ledger>,
}
impl Retained {
    pub(crate) fn new(serving: ServingContext) -> Self {
        Self {
            serving,
            window_modules: RefCell::default(),
            deferred_frees: RefCell::default(),
            kv_resident: Cell::new(None),
            vram_ledger: RefCell::default(),
        }
    }
}
