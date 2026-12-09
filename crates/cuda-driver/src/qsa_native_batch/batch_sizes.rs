//! The device buffers of the QSA native batch workspace, sized from the model's dims.

use crate::qsa_prompt_index::QsaWidths;

/// The dequantized-weight scratch never shrinks below 64 MiB: the Flash-Next workspace has always carried this much.
pub(super) const SCRATCH_FLOOR: usize = 64 << 20;
/// The finiteness status words: three `u32` flags.
const STATUS_BYTES: usize = 12;

/// The eight buffers at `capacity` rows: the F16 weight scratch, the activations `x`, the gates, the packed F16 rows,
/// the high and the low BF16 halves of the mixed input, the output `y` and the status words. `None` on overflow.
pub(crate) fn buffer_sizes(m: QsaWidths, capacity: usize) -> Option<[usize; 8]> {
    let widest_input = m.n.max(m.attended);
    let widest_output = m.q_full().max(m.n);
    let widest_matrix = m.q_full().checked_mul(m.n)?.max(m.n.checked_mul(m.attended)?);
    let rows = |row_bytes: usize| capacity.checked_mul(row_bytes);
    Some([
        widest_matrix.checked_mul(2)?.max(SCRATCH_FLOOR),
        rows(widest_input * 4)?,
        rows(m.attended * 4)?,
        rows(widest_input * 2)?,
        rows(m.n * 2)?,
        rows(m.n * 2)?,
        rows(widest_output * 4)?,
        STATUS_BYTES,
    ])
}

/// Bytes of the workspace at `capacity` rows.
pub(crate) fn total_bytes(m: QsaWidths, capacity: usize) -> Option<usize> {
    buffer_sizes(m, capacity)?.iter().try_fold(0usize, |sum, n| sum.checked_add(*n))
}

#[cfg(test)]
mod tests;
