//! The served form that keeps a trellis expert matrix as it is coded: for every matrix row the code blocks of the
//! row and then their f16 scales, 98 bytes per block of 256 weights. A stage file holds all code blocks of an expert
//! and then all its scales; this is a lossless reordering of those bytes. A row stays one contiguous piece, as in
//! every block format the engine slices by rows.

use super::trellis_block::CODE_BYTES;

const SCALE_BYTES: usize = 2;

/// Bytes of one block of 256 weights: the codes and the scale.
pub const TRELLIS_BLOCK_BYTES: usize = CODE_BYTES + SCALE_BYTES;

/// Writes the rows of one expert matrix of `blocks_per_row` blocks a row into `out` from the bytes of a stage file
/// expert. `stage` and `out` have the same length, a whole number of rows.
pub fn trellis_rows(stage: &[u8], blocks_per_row: usize, out: &mut [u8]) {
    let row_codes = blocks_per_row * CODE_BYTES;
    let row_scales = blocks_per_row * SCALE_BYTES;
    let rows = out.len() / (row_codes + row_scales);
    let (codes, scales) = stage.split_at(rows * row_codes);
    let sources = codes.chunks_exact(row_codes).zip(scales.chunks_exact(row_scales));
    for (row, (codes, scales)) in out.chunks_exact_mut(row_codes + row_scales).zip(sources) {
        row[..row_codes].copy_from_slice(codes);
        row[row_codes..].copy_from_slice(scales);
    }
}
