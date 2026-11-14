//! The PLE span carve of the prompt arena, split out by STRA-338 size pass 2.

use super::{Error, OriginalPleSpan, Result};

const PLE_SHAPES: [(OriginalPleSpan, usize, usize); 7] = [
    (OriginalPleSpan::Key, 10240, 4),
    (OriginalPleSpan::Qn, 10240, 4),
    (OriginalPleSpan::Gated, 10240, 4),
    (OriginalPleSpan::Value, 2560, 4),
    (OriginalPleSpan::Gate, 4, 4),
    (OriginalPleSpan::PackedEmbedding, 2560, 2),
    (OriginalPleSpan::PackedEmbeddingLow, 2560, 2),
];

/// `(offset, bytes)` of the `role` span for `rows` rows in the carve that starts at `start`.
pub(super) fn ple_extent(role: OriginalPleSpan, rows: usize, start: usize) -> Result<(usize, usize)> {
    let mut offset = start;
    for (candidate, columns, width) in PLE_SHAPES {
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
