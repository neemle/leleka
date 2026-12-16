//! SIDE_MIXER, QSA part (upstream `LELEKA_SIDE_MIXER=2`): the branches of a sparse-attention layer of the graph.
//!
//! In the literal order the layer is one chain on the capture stream. Its indexer chain (indexer key, tail snapshot,
//! indexer append, indexer query path, block scores and top-k) reads only the layer's mixed activations and the
//! indexer's own resident state, and its query chain (query projection, q/gate split, norm and RoPE) reads only the
//! q8_1 blocks of the mixed activations. Neither touches what the K/V projections, the K norm/RoPE and the K/V append
//! write (`kcur`, `vcur`, the KV pools), so both fork from the capture stream right after the layer's quantization and
//! join where they are first read: the indexer chain before the KV resolve (it selects the blocks), the query chain
//! before the decode attention. The launches are the literal ones and run in the same order inside each chain, so the
//! outputs are bitwise those of the in-line order; only the graph's dependency edges change.

use super::{OriginalVerifyWindowOps, Projection, Result, Rows, qsa_layer};

/// One sparse-attention layer of a window: its index among the QSA layers, the window rows and whether the rows run as
/// one batched launch.
#[derive(Clone, Copy)]
pub(super) struct QsaSideLayer {
    pub(super) q: usize,
    pub(super) rows: Rows,
    pub(super) batched: bool,
}

impl<'ctx> OriginalVerifyWindowOps<'_, '_, 'ctx> {
    /// The QSA layers run their indexer and query chains on side streams (not in a split window, as upstream).
    pub(super) fn side_qsa(&self) -> bool {
        self.policy.side.qsa && self.groups == 1 && self.capture.has_side()
    }
    /// Fork the indexer chain on side stream 0 and the query chain on side stream 1.
    pub(super) fn issue_qsa_side(&mut self, layer: QsaSideLayer) -> Result<()> {
        self.capture.side_fork(0)?;
        self.issue_indexer_chain(layer)?;
        self.capture.side_end(0)?;
        self.capture.side_fork(1)?;
        self.issue_query_chain(layer)?;
        self.capture.side_end(1)
    }
    /// The indexer's key, tail snapshot (before the first append), append, query path, block scores and top-k.
    fn issue_indexer_chain(&mut self, layer: QsaSideLayer) -> Result<()> {
        let QsaSideLayer { q, rows, batched } = layer;
        self.plan_launch(|p| p.qsa_index_k(q, rows, batched))?;
        if let Some(image) = self.fused_index_image(q)? {
            self.issue_index_rows(q, rows, image)?;
        } else {
            let base = &self.resources.base;
            base.qsa.capture_tail_snapshot(&base.journal, self.capture, q)?;
            base.qsa.capture_append_rows(&base.journal, self.capture, q, rows.begin..rows.end)?;
        }
        self.plan_launch(|p| p.qsa_index_q_path(q, rows, batched))?;
        self.plan_launch(|p| p.qsa_block_scores_topk(q, rows))
    }
    /// The query projection and its q/gate split, norm and RoPE.
    fn issue_query_chain(&mut self, layer: QsaSideLayer) -> Result<()> {
        let QsaSideLayer { q, rows, batched } = layer;
        self.plan_launch(|p| p.mmvq(qsa_layer(q), Projection::QsaQ, rows))?;
        self.plan_launch(|p| p.qsa_q_path(q, rows, batched))
    }
}
