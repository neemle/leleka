//! Bounded CPU decoding of GGML IQ4_XS blocks (256 values / 136 bytes).
//! Layout and arithmetic follow llama.cpp
//! 3cf03257f219afbe7334045ff7c6a06ac68c627d, `dequantize_row_iq4_xs`.
//! Uses the pinned IQ4_NL codebook (MIT, ggml authors; see ../LICENSE-GGML).
//! All FP16 scale encodings are admitted, including infinity and NaN.

use crate::{f16_bits_to_f32, iq4_nl::VALUES};

pub const BLOCK_BYTES: usize = 136;
pub const BLOCK_ELEMENTS: usize = 256;

/// Decode one complete block. Consumer nonfinite-value policy is unchanged:
/// infinity times a zero subblock multiplier produces NaN, as in pinned C.
pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let base = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let high = u16::from_le_bytes([block[2], block[3]]);
    let mut output = [0.0; BLOCK_ELEMENTS];
    for subblock in 0..8 {
        let low = (block[4 + subblock / 2] >> (4 * (subblock % 2))) & 15;
        let upper = ((high >> (2 * subblock)) & 3) as u8;
        let multiplier = i32::from(low | (upper << 4)) - 32;
        // Retain the C intermediate and multiplication order, including zero
        // signs and infinity * zero. Do not combine these two multiplications.
        let scale = base * multiplier as f32;
        for index in 0..16 {
            let packed = block[8 + 16 * subblock + index];
            output[32 * subblock + index] = scale * f32::from(VALUES[usize::from(packed & 15)]);
            output[32 * subblock + index + 16] =
                scale * f32::from(VALUES[usize::from(packed >> 4)]);
        }
    }
    Ok(output)
}

/// Decode into caller-owned storage without heap buffers or alignment needs.
/// Invalid shapes are rejected before any write; empty slices are a valid
/// zero-block operation. Each source block must have exactly 256 output values.
pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("IQ4_XS block and output lengths do not match".into());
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

    fn known_block(scale_bits: u16) -> [u8; BLOCK_BYTES] {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        // Explicit wire bytes: six-bit scales [0,15,16,31,32,33,48,63], hence
        // multipliers [-32,-17,-16,-1,0,1,16,31]. High bits are LE 0xfa50.
        block[2..8].copy_from_slice(&[0x50, 0xfa, 0xf0, 0xf0, 0x10, 0xf0]);
        for subblock in 0..8 {
            for index in 0..16 {
                block[8 + 16 * subblock + index] = index as u8 | ((15 - index as u8) << 4);
            }
        }
        block
    }

    #[test]
    fn known_scale_bytes_and_split_half_values_match() {
        let block = known_block(0x3800); // 0.5
        let actual = decode_block(&block).unwrap();
        // Expected scales and codebook values independently spelled out, not
        // unpacked with the decoder's shifts or shared table.
        let scales = [-16.0f32, -8.5, -8.0, -0.5, 0.0, 0.5, 8.0, 15.5];
        let codepoints = [
            -127.0f32, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0,
            53.0, 69.0, 89.0, 113.0,
        ];
        for (subblock, scale) in scales.into_iter().enumerate() {
            for (index, codepoint) in codepoints.into_iter().enumerate() {
                assert_eq!(
                    actual[32 * subblock + index].to_bits(),
                    (scale * codepoint).to_bits()
                );
                assert_eq!(
                    actual[32 * subblock + 31 - index].to_bits(),
                    (scale * codepoint).to_bits()
                );
            }
        }
        assert_eq!(actual[0], 2032.0);
        assert_eq!(actual[32], 1079.5);
        assert_eq!(actual[224], -1968.5);
        assert_eq!(actual[240], 1751.5);
    }

    fn assert_bad_shapes_rejected(source: &[u8], output: &mut [f32; 2 * BLOCK_ELEMENTS]) {
        for length in [0, 1, BLOCK_BYTES - 1, BLOCK_BYTES + 1, source.len() - 1] {
            output.fill(123.0);
            assert!(decode_into(&source[..length], output).is_err());
            assert_eq!(*output, [123.0; 2 * BLOCK_ELEMENTS]);
        }
        for length in [
            0,
            BLOCK_ELEMENTS - 1,
            BLOCK_ELEMENTS + 1,
            2 * BLOCK_ELEMENTS,
        ] {
            output.fill(123.0);
            assert!(decode_into(&source[..BLOCK_BYTES], &mut output[..length]).is_err());
            assert_eq!(*output, [123.0; 2 * BLOCK_ELEMENTS]);
        }
        decode_into(&[], &mut []).unwrap();
    }

    #[test]
    fn bulk_handles_unaligned_blocks_and_rejects_shapes_before_writes() {
        let blocks = [known_block(0x3800), known_block(0xbc00)];
        let mut storage = vec![0u8; BLOCK_BYTES * 2 + 16];
        let start = storage.as_ptr().align_offset(16) + 1;
        let source = &mut storage[start..start + BLOCK_BYTES * 2];
        assert_eq!(source.as_ptr().align_offset(16), 15);
        source[..BLOCK_BYTES].copy_from_slice(&blocks[0]);
        source[BLOCK_BYTES..].copy_from_slice(&blocks[1]);
        let mut output = [123.0; BLOCK_ELEMENTS * 2];
        decode_into(source, &mut output).unwrap();
        for (number, block) in blocks.iter().enumerate() {
            let single = decode_block(block).unwrap();
            for (index, value) in single.into_iter().enumerate() {
                assert_eq!(
                    output[number * BLOCK_ELEMENTS + index].to_bits(),
                    value.to_bits()
                );
            }
        }
        assert_bad_shapes_rejected(source, &mut output);
    }
    #[test]
    fn signed_zero_keeps_both_multiplication_signs() {
        for scale_bits in [0x0000u16, 0x8000] {
            let actual = decode_block(&known_block(scale_bits)).unwrap();
            for (subblock, multiplier_negative) in
                [true, true, true, true, false, false, false, false]
                    .into_iter()
                    .enumerate()
            {
                let negative_scale = (scale_bits == 0x8000) ^ multiplier_negative;
                assert_eq!(
                    actual[32 * subblock].to_bits(),
                    if negative_scale { 0 } else { 0x8000_0000 }
                );
                assert_eq!(
                    actual[32 * subblock + 16].to_bits(),
                    if negative_scale { 0x8000_0000 } else { 0 }
                );
            }
        }
    }

    #[test]
    fn nonfinite_scales_propagate_including_infinity_times_zero() {
        for scale_bits in [0x7c00u16, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00] {
            let block = known_block(scale_bits);
            let mut output = [0.0; BLOCK_ELEMENTS];
            decode_into(&block, &mut output).unwrap();
            let single = decode_block(&block).unwrap();
            for subblock in 0..8 {
                for element in 0..32 {
                    let index = 32 * subblock + element;
                    if scale_bits & 0x03ff != 0 || subblock == 4 {
                        assert!(output[index].is_nan() && single[index].is_nan());
                    } else {
                        assert!(output[index].is_infinite() && single[index].is_infinite());
                        let negative = (scale_bits & 0x8000 != 0)
                            ^ (subblock < 4)
                            ^ !(8..24).contains(&element);
                        assert_eq!(output[index].is_sign_negative(), negative);
                        assert_eq!(single[index].is_sign_negative(), negative);
                    }
                }
            }
        }
    }
}
