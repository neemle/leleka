//! `LELEKA_SM120_FUSED_QSA_PRELUDE`: the K/V rows and the indexer rows of a QSA layer as one launch each
//! (`original_verify_window_qsa/fused_prelude.rs`). Same operands as the per-row plans of `qsa_kv_append` and of the
//! journal's indexer append, taken from the same arena spans.

use super::{Error, Launch, PAGE_SIZE, QsaLayerAddrs, QsaWindow, Result, Rows};
use crate::original_verify::qsa::fused_prelude::{
    self, IndexImage, IndexRowsOperands, KvRowsOperands, KvRowsShape, plan_index_rows, plan_kv_rows,
};

impl<'a> QsaWindow<'a> {
    /// `qsa_kv_append` of all `rows` as one launch: the same step rows and K/V rows as the per-row launches.
    pub fn kv_rows(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Launch> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        let row_bytes = g.kv_heads * g.head_dim * 4;
        w.kv.validate(g)?;
        let ops = KvRowsOperands {
            step: self.span("step", s.tb * 16, s.n * 16)?,
            kcur: self.span("kcur", s.tb * row_bytes, s.n * row_bytes)?,
            vcur: self.span("vcur", s.tb * row_bytes, s.n * row_bytes)?,
            rows: s.n,
        };
        let shape = KvRowsShape { kv_heads: g.kv_heads, head_dim: g.head_dim, page_size: PAGE_SIZE as usize };
        plan_kv_rows(&w.kv, ops, shape)
    }

    /// The journal's tail snapshot (first row group only) and indexer append of `rows` as one launch.
    pub fn index_rows(&self, q: usize, image: &IndexImage, rows: Rows) -> Result<Launch> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        let key_bytes = g.index_dim * 4;
        let tail_bytes = (g.index_block - 1) * key_bytes;
        if !fused_prelude::index_dim_supported(g.index_dim) {
            return Err(Error::InvalidQwenShape);
        }
        let ops = IndexRowsOperands {
            raw: self.span("idx_raw_L", (q * g.max_t + s.tb) * key_bytes, s.n * key_bytes)?,
            step: self.span("step", s.tb * 16, s.n * 16)?,
            snapshot: if rows.group == 0 { self.span("tail_snap", q * tail_bytes, tail_bytes)? } else { 0 },
            rows: s.n,
            max_cells: g.max_cells,
        };
        plan_index_rows(image, ops)
    }
}
