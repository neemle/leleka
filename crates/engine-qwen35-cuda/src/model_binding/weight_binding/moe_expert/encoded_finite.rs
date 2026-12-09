//! Exact finite admission for nine routed packed formats, without F32 materialization.
//! Pinned scalar decoders live in quant-core for six of them; IQ2_XXS, IQ2_XS and IQ1_M have none, so their values
//! are not decoded here, only the scale that every decoded value of a block is a bounded multiple of.
use super::{E, InputResult};

/// Bytes of one block of the formats whose rows are admitted by their scale.
const BLOCK_BYTES: [(u32, usize); 9] =
    [(16, 66), (17, 74), (29, 56), (18, 98), (21, 110), (22, 82), (23, 136), (20, 18), (42, 18)];

pub(super) fn validate_row(kind: u32, bytes: &[u8], values: usize) -> InputResult<()> {
    let block_bytes = BLOCK_BYTES.iter().find(|entry| entry.0 == kind).ok_or(E::UnsupportedKind)?.1;
    if bytes.len() != super::super::decode::row_bytes(kind, values)? {
        return Err(E::Geometry);
    }
    check_half_scales(kind, bytes, block_bytes)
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
    for block in bytes.chunks_exact(block_bytes) {
        let scale = scale_bits(kind, block);
        if scale & 0x7c00 == 0x7c00 {
            return Err(if kind == 21 { E::Geometry } else { E::NonFinite });
        }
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
