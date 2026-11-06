//! Allocation-free CPU decoding of GGML Q5_K blocks (256 values / 176 bytes).
//! Layout and arithmetic follow llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
//! `dequantize_row_q5_K` / `block_q5_K` (MIT, ggml authors; ../LICENSE-GGML).
//! All FP16 encodings are admitted; consumers retain their nonfinite policy.

use crate::{f16_bits_to_f32, k_scale_min::scale_min};

pub const BLOCK_BYTES: usize = 176;
pub const BLOCK_ELEMENTS: usize = 256;

pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let base = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let minimum = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales: &[u8; 12] = block[4..16].try_into().expect("fixed Q5_K scale header");
    let mut output = [0.0; BLOCK_ELEMENTS];
    for pair in 0..4 {
        let (s1, m1) = scale_min(scales, 2 * pair);
        let (s2, m2) = scale_min(scales, 2 * pair + 1);
        let d1 = base * f32::from(s1);
        let min1 = minimum * f32::from(m1);
        let d2 = base * f32::from(s2);
        let min2 = minimum * f32::from(m2);
        let low_mask = 1u8 << (2 * pair);
        let high_mask = 2u8 << (2 * pair);
        for lane in 0..32 {
            let packed = block[48 + 32 * pair + lane];
            // The same high-bit lane is reused across all four 64-value pairs;
            // each pair selects a different bit for each 32-element half.
            let high = block[16 + lane];
            let low_quant = (packed & 15) + if high & low_mask != 0 { 16 } else { 0 };
            let high_quant = (packed >> 4) + if high & high_mask != 0 { 16 } else { 0 };
            output[64 * pair + lane] = d1 * f32::from(low_quant) - min1;
            output[64 * pair + lane + 32] = d2 * f32::from(high_quant) - min2;
        }
    }
    Ok(output)
}

/// Shape errors leave all output untouched. Empty slices form a zero-block
/// operation; arbitrary source alignment is supported without a heap buffer.
pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("Q5_K block and output lengths do not match".into());
    }
    for (block, values) in blocks
        .as_chunks::<BLOCK_BYTES>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<BLOCK_ELEMENTS>().0.iter_mut())
    {
        values.copy_from_slice(&decode_block(block)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known_block() -> [u8; BLOCK_BYTES] {
        let mut block = [0u8; BLOCK_BYTES];
        block[..4].copy_from_slice(&[0x00, 0x38, 0x00, 0x34]); // d=0.5, dmin=0.25
        block[4..16].copy_from_slice(&[
            0x41, 0x82, 0xc3, 0x04, 0x45, 0x86, 0xc7, 0x08, 0x21, 0x43, 0x65, 0x87,
        ]);
        for lane in 0..32 {
            block[16 + lane] = 1 << (lane % 8);
        }
        for pair in 0..4 {
            for lane in 0..32 {
                block[48 + 32 * pair + lane] = (lane % 16) as u8 | (((15 - lane % 16) as u8) << 4);
            }
        }
        block
    }

    #[test]
    fn independent_wire_values_cover_scale_minimum_nibbles_and_high_masks() {
        let actual = decode_block(&known_block()).unwrap();
        let scale = [0.5f32, 1.0, 1.5, 2.0, 8.5, 17.5, 26.5, 3.5];
        let minimum = [1.25f32, 1.5, 1.75, 2.0, 4.5, 9.0, 13.5, 2.0];
        for subblock in 0..8 {
            for lane in 0..32 {
                let nibble = if subblock % 2 == 0 {
                    lane % 16
                } else {
                    15 - lane % 16
                };
                let high = if lane % 8 == subblock { 16 } else { 0 };
                let expected = scale[subblock] * (nibble + high) as f32 - minimum[subblock];
                assert_eq!(actual[32 * subblock + lane].to_bits(), expected.to_bits());
            }
        }
        assert_eq!(actual[0], 6.75);
        assert_eq!(actual[33], 28.5);
        assert_eq!(actual[71], 8.75);
        assert_eq!(actual[255], 54.0);
    }

    #[test]
    fn each_high_bit_maps_only_to_its_32_element_subblock() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
        for bit in 0..8 {
            block[16..48].fill(1 << bit);
            let actual = decode_block(&block).unwrap();
            for (element, value) in actual.into_iter().enumerate() {
                assert_eq!(value, if element / 32 == bit { 16.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn bulk_unaligned_and_bad_shapes_preserve_output_contract() {
        let block = known_block();
        let mut storage = vec![0u8; 2 * BLOCK_BYTES + 16];
        let start = storage.as_ptr().align_offset(16) + 1;
        let source = &mut storage[start..start + 2 * BLOCK_BYTES];
        assert_eq!(source.as_ptr().align_offset(16), 15);
        source[..BLOCK_BYTES].copy_from_slice(&block);
        source[BLOCK_BYTES..].copy_from_slice(&block);
        let mut output = [123.0; 2 * BLOCK_ELEMENTS];
        decode_into(source, &mut output).unwrap();
        let expected = decode_block(&block).unwrap();
        assert_eq!(&output[..BLOCK_ELEMENTS], &expected);
        assert_eq!(&output[BLOCK_ELEMENTS..], &expected);
        for length in [0, 1, BLOCK_BYTES - 1, BLOCK_BYTES + 1, source.len() - 1] {
            output.fill(123.0);
            assert!(decode_into(&source[..length], &mut output).is_err());
            assert_eq!(output, [123.0; 2 * BLOCK_ELEMENTS]);
        }
        for length in [
            0,
            BLOCK_ELEMENTS - 1,
            BLOCK_ELEMENTS + 1,
            2 * BLOCK_ELEMENTS,
        ] {
            output.fill(123.0);
            assert!(decode_into(&source[..BLOCK_BYTES], &mut output[..length]).is_err());
            assert_eq!(output, [123.0; 2 * BLOCK_ELEMENTS]);
        }
        decode_into(&[], &mut []).unwrap();
    }

    fn set_scales(block: &mut [u8; BLOCK_BYTES], d: u16, min: u16) {
        block[..2].copy_from_slice(&d.to_le_bytes());
        block[2..4].copy_from_slice(&min.to_le_bytes());
    }

    fn assert_signed_zero_products(block: &mut [u8; BLOCK_BYTES]) {
        for (d, min, expected) in [
            (0u16, 0u16, 0u32),
            (0x8000, 0, 0x8000_0000),
            (0, 0x8000, 0),
            (0x8000, 0x8000, 0),
        ] {
            set_scales(block, d, min);
            assert!(decode_block(block).unwrap().iter().all(|v| v.to_bits() == expected));
        }
    }

    fn assert_infinite_scales(block: &mut [u8; BLOCK_BYTES]) {
        for (d, min, expected_sign) in [
            (0x7c00u16, 0x3c00u16, false),
            (0xfc00, 0x3c00, true),
            (0x3c00, 0x7c00, true),
            (0x3c00, 0xfc00, false),
        ] {
            set_scales(block, d, min);
            let mut output = [0.0; BLOCK_ELEMENTS];
            decode_into(block, &mut output).unwrap();
            assert!(
                output
                    .iter()
                    .all(|v| v.is_infinite() && v.is_sign_negative() == expected_sign)
            );
        }
    }

    fn assert_nan_scales(block: &mut [u8; BLOCK_BYTES]) {
        for (d, min) in [
            (0x7c00u16, 0x7c00u16),
            (0xfc00, 0xfc00),
            (0x7c01, 0x3c00),
            (0x3c00, 0xfc01),
        ] {
            set_scales(block, d, min);
            assert!(decode_block(block).unwrap().iter().all(|v| v.is_nan()));
        }
    }

    fn assert_nan_from_zero_factors(block: &mut [u8; BLOCK_BYTES]) {
        set_scales(block, 0x7c00, 0);
        block[48..].fill(0); // Infinity times quant zero.
        assert!(decode_block(block).unwrap().iter().all(|v| v.is_nan()));
        block[48..].fill(0x11);
        block[4..16].fill(0); // Infinity times scale zero.
        assert!(decode_block(block).unwrap().iter().all(|v| v.is_nan()));
        set_scales(block, 0x3c00, 0x7c00); // Infinite minimum times zero.
        assert!(decode_block(block).unwrap().iter().all(|v| v.is_nan()));
    }

    #[test]
    fn signed_zero_and_nonfinite_arithmetic_is_admitted() {
        let mut block = [0u8; BLOCK_BYTES];
        block[4..16].copy_from_slice(&[1, 1, 1, 1, 1, 1, 1, 1, 0x11, 0x11, 0x11, 0x11]);
        block[48..].fill(0x11);
        assert_signed_zero_products(&mut block);
        assert_infinite_scales(&mut block);
        assert_nan_scales(&mut block);
        assert_nan_from_zero_factors(&mut block);
    }
}
