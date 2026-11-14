//! `LELEKA_SM120_FUSED_QSA_PRELUDE`, indexer half: the tail snapshot and the row appends of a QSA layer index image
//! as the one launch `leleka_verify_qsa_index_rows` (`qsa/fused_prelude.rs`). The K/V half is a planner plan
//! (`QsaWindow::kv_rows`) and needs no journal.
//!
//! The launch sits where `capture_append_rows` of the journal sits (after the K/V append in the in-line order,
//! inside the indexer chain on the side stream with `SIDE_QSA`), and the snapshot that precedes the first row in the
//! literal order is its first step, so the order the side branches rely on is unchanged.

use super::{OriginalVerifyWindowOps, Result, Rows, qsa};
use qsa::fused_prelude::IndexImage;

impl<'ctx> OriginalVerifyWindowOps<'_, '_, 'ctx> {
    /// The index image of QSA layer `q` when this window fuses the indexer rows: the switch is on and the retained
    /// RoPE is the analytic variant (the table variant keeps the per-row launches).
    pub(super) fn fused_index_image(&self, q: usize) -> Result<Option<IndexImage>> {
        if !self.policy.qsa.fused_prelude {
            return Ok(None);
        }
        self.resources.base.qsa.index_image(&self.resources.base.journal, q)
    }
    /// Record the snapshot (first row group) and the append of `rows` as one launch on the current stream.
    pub(super) fn issue_index_rows(&mut self, q: usize, rows: Rows, image: IndexImage) -> Result<()> {
        self.plan_launch(|p| p.qsa_index_rows(q, rows, &image))
    }
}
