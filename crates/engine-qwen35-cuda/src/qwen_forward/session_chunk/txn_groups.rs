//! Groups of cohesive fields of `QwenChunkTxn`, moved out of it by STRA-338 (size): the fields keep their declaration
//! order inside the transaction, so the drop order is unchanged.

use super::{ActiveMicroWindow, AttentionSource, LayerId, Rc};

/// The layer whose batched rows are staged, the rows' identity tokens and how many are completed.
#[derive(Default)]
pub(super) struct BatchProgress {
    pub(super) layer: Option<LayerId>,
    pub(super) rows: Vec<Option<Rc<()>>>,
    pub(super) completed: usize,
}

/// The attention layer in flight: the next row, the sources taken so far and the authorized row.
#[derive(Default)]
pub(super) struct AttentionProgress {
    pub(super) layer: Option<LayerId>,
    pub(super) next: usize,
    pub(super) sources: Vec<Option<AttentionSource>>,
    pub(super) authorized: Option<usize>,
}

/// The micro-window cursor and the active window (plus the test-only probes).
pub(super) struct MicroProgress {
    pub(super) cursor: usize,
    pub(super) active: Option<ActiveMicroWindow>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) test_width: usize,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) test_window_journal: Vec<(u32, usize, usize)>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) test_partial_words: usize,
}

impl MicroProgress {
    pub(super) fn new() -> Self {
        Self {
            cursor: 0,
            active: None,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_width: 64,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_window_journal: Vec::new(),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_partial_words: 0,
        }
    }
}
