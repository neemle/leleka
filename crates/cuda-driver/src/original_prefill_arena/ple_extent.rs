//! The PLE span carve of the prompt arena, split out by STRA-338 size pass 2.

use super::{Error, OriginalPleSpan, Result};
use crate::Dims;

/// The roles in carve order with their columns (per row) and element width.
fn ple_shapes(model: Dims) -> [(OriginalPleSpan, usize, usize); 7] {
    let (r, n) = (model.hc_width(), model.n);
    [
        (OriginalPleSpan::Key, r, 4),
        (OriginalPleSpan::Qn, r, 4),
        (OriginalPleSpan::Gated, r, 4),
        (OriginalPleSpan::Value, n, 4),
        (OriginalPleSpan::Gate, model.hc, 4),
        (OriginalPleSpan::PackedEmbedding, n, 2),
        (OriginalPleSpan::PackedEmbeddingLow, n, 2),
    ]
}

/// Bytes of one row of the whole PLE carve: the sum the sub-batch capacity divides the region by.
pub(super) fn ple_row_bytes(model: Dims, bf16x2: bool) -> usize {
    let (r, n) = (model.hc_width(), model.n);
    (3 * r + n + model.hc) * 4 + n * if bf16x2 { 4 } else { 2 } + 4096
}

/// `(offset, bytes)` of the `role` span for `rows` rows in the carve that starts at `start`.
pub(super) fn ple_extent(model: Dims, role: OriginalPleSpan, rows: usize, start: usize) -> Result<(usize, usize)> {
    let mut offset = start;
    for (candidate, columns, width) in ple_shapes(model) {
        let bytes = rows.checked_mul(columns).and_then(|n| n.checked_mul(width)).ok_or(Error::InvalidSize)?;
        if std::mem::discriminant(&candidate) == std::mem::discriminant(&role) {
            return Ok((offset, bytes));
        }
        // Original local carve_f adds only255, unlike global Alloc::take.
        offset =
            offset.checked_add(bytes.checked_add(255).ok_or(Error::InvalidSize)? & !255).ok_or(Error::InvalidSize)?;
    }
    Err(Error::InvalidQwenShape)
}
