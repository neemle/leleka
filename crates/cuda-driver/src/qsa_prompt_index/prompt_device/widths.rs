//! The widths of the rows of the sparse-attention prompt pipeline of one model, taken from its dims, and the sizes of
//! the weight matrices that read them.

use super::{OriginalQsaPromptDevice, QsaNativeKind};
use crate::Dims;

/// Widths in values; the byte widths are these times the element size of the span (4 for F32, 2 for F16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaWidths {
    /// Hidden width: the input of every projection and the width of the block the Out projection writes.
    pub n: usize,
    /// One K or V row: the kv heads of the head dimension.
    pub kv: usize,
    /// One attended row: the heads of the head dimension; also the input of the Out projection.
    pub attended: usize,
    pub head_dim: usize,
    pub index_dim: usize,
    /// The index query: the indexer heads of the indexer key length.
    pub index_query: usize,
}

impl QsaWidths {
    pub const fn of(dims: Dims) -> Self {
        Self {
            n: dims.n,
            kv: dims.kv_heads * dims.head_dim,
            attended: dims.heads * dims.head_dim,
            head_dim: dims.head_dim,
            index_dim: dims.index_dim,
            index_query: dims.index_heads * dims.index_dim,
        }
    }
    /// The query with its gate, interleaved per head: the strided `Qf`.
    pub const fn q_full(&self) -> usize {
        2 * self.attended
    }
    /// Bytes of an `rows x k` weight matrix: blocks of `kind`, or BF16 when `kind` is `None`.
    pub fn matrix_bytes(kind: Option<QsaNativeKind>, rows: usize, k: usize) -> usize {
        rows * kind.map_or(k * 2, |kind| kind.row_bytes(k))
    }
    /// Byte sizes of the six projection matrices: K, V, Q (full), index K, index Q, Out.
    pub fn matrix_sizes(&self, kinds: [Option<QsaNativeKind>; 3], out: QsaNativeKind) -> [usize; 6] {
        let [k, v, q] = kinds;
        [
            Self::matrix_bytes(k, self.kv, self.n),
            Self::matrix_bytes(v, self.kv, self.n),
            Self::matrix_bytes(q, self.q_full(), self.n),
            Self::matrix_bytes(None, self.index_dim, self.n),
            Self::matrix_bytes(None, self.index_query, self.n),
            Self::matrix_bytes(Some(out), self.n, self.attended),
        ]
    }
    /// Byte sizes of the four norm weights: the query and key norms over the head dimension, then the two index norms.
    pub const fn norm_sizes(&self) -> [usize; 4] {
        [self.head_dim * 4, self.head_dim * 4, self.index_dim * 4, self.index_dim * 4]
    }
}

impl OriginalQsaPromptDevice<'_> {
    pub(super) fn widths(&self) -> QsaWidths {
        QsaWidths::of(self.context.dims())
    }
}

#[cfg(test)]
mod tests;
