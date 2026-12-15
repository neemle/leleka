//! Exact finite admission for nine routed packed formats, without F32 materialization.
//! Pinned scalar decoders live in quant-core for six of them; IQ2_XXS, IQ2_XS and IQ1_M have none, so their values
//! are not decoded here, only the scale that every decoded value of a block is a bounded multiple of.
use super::{E, InputResult};
use leleka_model_format::qwen4exp::{TRELLIS_BLOCK_BYTES, TRELLIS_EXPERT_KIND};

/// Bytes of one block of the formats whose rows are admitted by their scale.
const BLOCK_BYTES: [(u32, usize); 10] =
    [(8, 34), (16, 66), (17, 74), (29, 56), (18, 98), (21, 110), (22, 82), (23, 136), (20, 18), (42, 18)];

/// The finite admission of one row of `values` values (the oracle `validate_rows` is checked against).
#[cfg(test)]
fn validate_row(kind: u32, bytes: &[u8], values: usize) -> InputResult<()> {
    let block_bytes = checked_row_bytes(kind, bytes.len(), values)?;
    check_half_scales(kind, bytes, block_bytes)
}

/// `validate_row` of every whole `row_bytes` row of `bytes` (a trailing partial row is not read, as
/// `chunks_exact` leaves it), with the table lookup and the row length checked once per matrix rather than per row:
/// the prompt path admits every routed expert of a chunk through here (thousands of rows per expert).
pub(super) fn validate_rows(kind: u32, bytes: &[u8], (row_bytes, values): (usize, usize)) -> InputResult<()> {
    let rows = bytes.chunks_exact(row_bytes).len();
    if rows == 0 {
        return Ok(());
    }
    if kind == TRELLIS_EXPERT_KIND {
        return check_trellis_matrix(bytes, (row_bytes, values));
    }
    let block_bytes = checked_row_bytes(kind, row_bytes, values)?;
    if !row_bytes.is_multiple_of(block_bytes) {
        // blocks do not tile the rows: each row's tail is skipped, as the per-row scan does
        return bytes.chunks_exact(row_bytes).try_for_each(|row| check_half_scales(kind, row, block_bytes));
    }
    // whole rows of whole blocks: the blocks of all rows in order are the blocks of the rows in order
    check_half_scales(kind, &bytes[..rows * row_bytes], block_bytes)
}

/// A whole trellis matrix ends with the FP16 scales of all its blocks; the code bytes before them may hold any
/// pattern. `row_bytes` is the share of one row in both planes.
fn check_trellis_matrix(bytes: &[u8], (row_bytes, values): (usize, usize)) -> InputResult<()> {
    let row = super::super::decode::row_bytes(TRELLIS_EXPERT_KIND, values)?;
    if row_bytes != row || !bytes.len().is_multiple_of(row_bytes) {
        return Err(E::Geometry);
    }
    let codes = bytes.len() / TRELLIS_BLOCK_BYTES * (TRELLIS_BLOCK_BYTES - 2);
    let scales = bytes[codes..].as_chunks::<2>().0;
    if scales.iter().any(|scale| u16::from_le_bytes(*scale) & 0x7c00 == 0x7c00) {
        return Err(E::NonFinite);
    }
    Ok(())
}

/// The block bytes of `kind`, once its rows of `values` values are `row_bytes` long.
fn checked_row_bytes(kind: u32, row_bytes: usize, values: usize) -> InputResult<usize> {
    let block_bytes = BLOCK_BYTES.iter().find(|entry| entry.0 == kind).ok_or(E::UnsupportedKind)?.1;
    if row_bytes != super::super::decode::row_bytes(kind, values)? {
        return Err(E::Geometry);
    }
    Ok(block_bytes)
}

/// The FP16 scale of one block: the leading half, or for IQ1_M (56 bytes: 32 of `qs`, 16 of `qh`, four 16-bit
/// sub-scales from offset 48) the four nibbles the sub-scales carry in their top bits.
fn scale_bits(kind: u32, block: &[u8]) -> u16 {
    if kind != 29 {
        return u16::from_le_bytes([block[0], block[1]]);
    }
    let sub = |i: usize| u16::from_le_bytes([block[48 + 2 * i], block[49 + 2 * i]]);
    (sub(0) >> 12) | ((sub(1) >> 8) & 0x00f0) | ((sub(2) >> 4) & 0x0f00) | (sub(3) & 0xf000)
}

/// Every block's FP16 scale is finite.
fn check_half_scales(kind: u32, bytes: &[u8], block_bytes: usize) -> InputResult<()> {
    // These layouts contain exactly one FP16 float field, at offset0. All
    // remaining fields select bounded integers/signs. For a finite half scale:
    // IQ3_XXS <=65504*15.5*.5*255; IQ2_S <=65504*15.5*.25*255;
    // IQ3_S <=65504*31*255; IQ4_XS <=65504*32*127;
    // IQ4_NL <=65504*127; Q2_0 <=65504*2. Every intermediate is finite F32.
    // Conversely, any NaN/Inf half makes at least one decoded value nonfinite
    // (including Inf*0 ->NaN). IQ3_S refuses in decode_block itself, which
    // row() maps to Geometry; the other five reach its final NonFinite scan.
    // IQ2_XXS and IQ2_XS lay out the same way: one half at offset 0, then bounded integer codes and signs, so a
    // finite scale bounds every decoded value. IQ1_M keeps its half in the top nibbles of four 16-bit sub-scales.
    let nonfinite = |scale: u16| scale & 0x7c00 == 0x7c00;
    let mut blocks = bytes.chunks_exact(block_bytes);
    let refused = if kind == 29 {
        blocks.any(|block| nonfinite(scale_bits(29, block)))
    } else {
        blocks.any(|block| nonfinite(u16::from_le_bytes([block[0], block[1]])))
    };
    if refused {
        return Err(if kind == 21 { E::Geometry } else { E::NonFinite });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::decode;
    use super::*;

    fn compare_original_first(kind: u32, bytes: &[u8], values: usize) {
        let original = decode::row(kind, bytes, values).map(|_| ());
        let encoded = validate_row(kind, bytes, values);
        assert_eq!(encoded, original, "kind={kind} values={values} bytes={}", bytes.len());
    }

    /// One block-quantised kind: its id, bytes per block, values per block and values per row.
    #[derive(Clone, Copy)]
    struct Shape {
        kind: u32,
        block_bytes: usize,
        elements: usize,
        row_values: usize,
    }

    /// Full half domain, including both signs, zeros, subnormals, NaNs,
    /// infinities and largest finite values. Code fields vary independently.
    fn scan_half_domain(s: Shape) {
        let mut block = vec![0u8; s.block_bytes];
        for bits in 0..=u16::MAX {
            block[..2].copy_from_slice(&bits.to_le_bytes());
            for (index, code) in block[2..].iter_mut().enumerate() {
                *code = (index as u8).wrapping_mul(73).wrapping_add(bits as u8) ^ (bits >> 8) as u8;
            }
            compare_original_first(s.kind, &block, s.elements);
        }
    }

    /// All possible packed bytes exercise every code/sign/scale-bit
    /// choice at maximum finite scale, proving no F32 overflow refusal.
    fn scan_maximum_scale_codes(s: Shape) {
        let mut block = vec![0u8; s.block_bytes];
        for code in 0..=u8::MAX {
            block.fill(code);
            block[..2].copy_from_slice(&0x7bffu16.to_le_bytes());
            compare_original_first(s.kind, &block, s.elements);
            block[..2].copy_from_slice(&0xfbffu16.to_le_bytes());
            compare_original_first(s.kind, &block, s.elements);
        }
    }

    fn finite_row(s: Shape) -> Vec<u8> {
        let blocks = s.row_values / s.elements;
        let mut row = vec![0u8; blocks * s.block_bytes];
        for (index, cell) in row.chunks_exact_mut(s.block_bytes).enumerate() {
            cell.fill((index as u8).wrapping_mul(37));
            let scale = [0x0000u16, 0x8000, 0x0001, 0x8001, 0x7bff, 0xfbff][index % 6];
            cell[..2].copy_from_slice(&scale.to_le_bytes());
        }
        row
    }

    fn scan_nonfinite_scales(s: Shape, row: &mut [u8]) {
        let blocks = s.row_values / s.elements;
        for bad_block in [0, blocks / 2, blocks - 1] {
            for nonfinite in [0x7c00u16, 0xfc00, 0x7c01, 0xffff] {
                let start = bad_block * s.block_bytes;
                let saved = [row[start], row[start + 1]];
                row[start..start + 2].copy_from_slice(&nonfinite.to_le_bytes());
                compare_original_first(s.kind, row, s.row_values);
                row[start..start + 2].copy_from_slice(&saved);
            }
        }
    }

    /// Actual GU/Down row extents. Never infer the oracle from this scan.
    fn scan_row_extents(s: Shape) {
        let mut row = finite_row(s);
        compare_original_first(s.kind, &row, s.row_values);
        scan_nonfinite_scales(s, &mut row);
        compare_original_first(s.kind, &row[..row.len() - 1], s.row_values);
        row.push(0);
        compare_original_first(s.kind, &row, s.row_values);
    }

    fn scan_empty_counts(s: Shape) {
        compare_original_first(s.kind, &[], 0);
        compare_original_first(s.kind, &[], s.elements - 1);
        compare_original_first(s.kind, &[], usize::MAX);
        // Largest aligned count is refused by exact encoded length before any allocation.
        let largest_aligned_values = usize::MAX - usize::MAX % s.elements;
        compare_original_first(s.kind, &[], largest_aligned_values);
    }

    #[test]
    fn the_three_qwen4_formats_without_a_decoder_check_their_scale_and_extent() {
        // (kind, block bytes) at the 2048-value gate/up rows of Qwen4: 8 blocks per row.
        for (kind, block_bytes) in [(16, 66), (17, 74), (29, 56)] {
            let mut row = vec![0x11u8; 8 * block_bytes];
            assert_eq!(validate_row(kind, &row, 2048), Ok(()), "kind {kind}");
            assert_eq!(validate_row(kind, &row[1..], 2048), Err(E::Geometry), "kind {kind}");
            assert_eq!(validate_row(kind, &row, 2047), Err(E::Geometry), "kind {kind}");
            // A nonfinite scale in any block refuses the row.
            for block in [0, 3, 7] {
                let saved = row.clone();
                let at = block * block_bytes;
                if kind == 29 {
                    // All four nibbles 0xf in the sub-scales' top bits: half 0xffff, exponent all ones.
                    for i in 0..4 {
                        row[at + 49 + 2 * i] |= 0xf0;
                    }
                } else {
                    row[at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
                }
                assert_eq!(validate_row(kind, &row, 2048), Err(E::NonFinite), "kind {kind} block {block}");
                row = saved;
            }
        }
    }

    /// The per-row scan `validate_rows` replaced: every whole row through `validate_row`, the tail left unread.
    fn per_row(kind: u32, bytes: &[u8], (row_bytes, values): (usize, usize)) -> InputResult<()> {
        bytes.chunks_exact(row_bytes).try_for_each(|row| validate_row(kind, row, values))
    }

    /// (kind, block bytes, values per row): every encoded kind, Flash-Next and Qwen4 row widths.
    const WHOLE_MATRIX_SHAPES: [(u32, usize, usize); 11] = [
        (18, 98, 2560),
        (21, 110, 2560),
        (22, 82, 2560),
        (23, 136, 2560),
        (20, 18, 640),
        (42, 18, 640),
        (16, 66, 2048),
        (17, 74, 2048),
        (29, 56, 2048),
        (18, 98, 512),
        (21, 110, 512),
    ];

    /// Six rows and half a block of tail, with a finite scale in every block (IQ1_M: the top nibbles of the sub-scales
    /// cleared).
    fn finite_matrix(kind: u32, (row_bytes, block_bytes): (usize, usize)) -> Vec<u8> {
        let mut matrix: Vec<u8> = (0..6 * row_bytes + block_bytes / 2).map(|i| (i * 37 % 251) as u8).collect();
        for block in matrix.chunks_exact_mut(block_bytes) {
            if kind == 29 {
                (0..4).for_each(|i| block[49 + 2 * i] &= 0x0f);
            } else {
                block[1] &= 0x3b;
            }
        }
        matrix
    }

    /// `matrix` with a nonfinite scale in block `at`, or in the unread tail when the block is past the six rows.
    fn with_nonfinite_scale(kind: u32, matrix: &[u8], (row_bytes, block_bytes): (usize, usize), at: usize) -> Vec<u8> {
        let mut bad = matrix.to_vec();
        let start = at * block_bytes;
        if start + block_bytes > bad.len() {
            bad[6 * row_bytes..].iter_mut().for_each(|b| *b = 0xff);
        } else if kind == 29 {
            (0..4).for_each(|i| bad[start + 49 + 2 * i] |= 0xf0);
        } else {
            bad[start + 1] = 0x7c;
        }
        bad
    }

    #[test]
    fn the_whole_matrix_scan_answers_as_the_per_row_scan() {
        for (kind, block_bytes, values) in WHOLE_MATRIX_SHAPES {
            let row_bytes = decode::row_bytes(kind, values).unwrap();
            let blocks = row_bytes / block_bytes;
            let matrix = finite_matrix(kind, (row_bytes, block_bytes));
            let shape = (row_bytes, values);
            assert_eq!(validate_rows(kind, &matrix, shape), Ok(()), "kind {kind}");
            assert_eq!(validate_rows(kind, &matrix, shape), per_row(kind, &matrix, shape));
            for at in [0, 3 * blocks + 1, 6 * blocks - 1, 6 * blocks] {
                let bad = with_nonfinite_scale(kind, &matrix, (row_bytes, block_bytes), at);
                assert_eq!(validate_rows(kind, &bad, shape), per_row(kind, &bad, shape), "kind {kind} block {at}");
            }
            for shape in [(row_bytes - 1, values), (row_bytes, values + 1), (matrix.len() + 1, values)] {
                assert_eq!(validate_rows(kind, &matrix, shape), per_row(kind, &matrix, shape), "kind {kind} {shape:?}");
            }
        }
        assert_eq!(validate_rows(99, &[0; 64], (32, 256)), per_row(99, &[0; 64], (32, 256)));
    }

    #[test]
    fn a_trellis_matrix_is_admitted_by_the_scales_that_end_it() {
        // three Down rows of Qwen4: 512 values, two blocks
        let shape = (2 * 98, 512);
        let mut matrix = vec![0x11u8; 3 * shape.0];
        assert_eq!(validate_rows(200, &matrix, shape), Ok(()));
        matrix[shape.0..shape.0 + 192].fill(0xff);
        assert_eq!(validate_rows(200, &matrix, shape), Ok(()), "code bytes may hold any pattern");
        let scales = 6 * 96;
        for scale in [scales, scales + 6, 3 * shape.0 - 2] {
            let mut bad = matrix.clone();
            bad[scale..scale + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
            assert_eq!(validate_rows(200, &bad, shape), Err(E::NonFinite), "scale at {scale}");
        }
        assert_eq!(validate_rows(200, &matrix, (195, 512)), Err(E::Geometry));
        assert_eq!(validate_rows(200, &matrix[..shape.0 + 98], shape), Err(E::Geometry), "a partial row");
    }

    #[test]
    fn iq1_m_assembles_its_half_from_the_four_sub_scale_nibbles() {
        let mut block = vec![0u8; 56];
        let word = |block: &mut Vec<u8>, i: usize, value: u16| {
            block[48 + 2 * i..50 + 2 * i].copy_from_slice(&value.to_le_bytes());
        };
        // 0x3c00 is 1.0 in half precision: its nibbles 0, 0, 0xc, 0x3 from the low one up sit in the top four bits of
        // sub-scales 0 to 3.
        word(&mut block, 0, 0x0000);
        word(&mut block, 1, 0x0000);
        word(&mut block, 2, 0xc000);
        word(&mut block, 3, 0x3000);
        assert_eq!(scale_bits(29, &block), 0x3c00);
        word(&mut block, 3, 0xf000);
        word(&mut block, 2, 0xf000);
        word(&mut block, 1, 0xf000);
        assert_eq!(scale_bits(29, &block) & 0x7c00, 0x7c00);
    }

    #[test]
    fn original_decoder_first_all_half_scales_codes_and_row_boundaries() {
        for (kind, block_bytes, elements, row_values) in [
            (18, 98, 256, 2560),
            (21, 110, 256, 2560),
            (22, 82, 256, 2560),
            (23, 136, 256, 2560),
            (20, 18, 32, 640),
            (42, 18, 64, 640),
        ] {
            let shape = Shape { kind, block_bytes, elements, row_values };
            scan_half_domain(shape);
            scan_maximum_scale_codes(shape);
            scan_row_extents(shape);
            scan_empty_counts(shape);
        }
        compare_original_first(99, &[], 256);
    }
}
