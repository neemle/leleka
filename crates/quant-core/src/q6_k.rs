//! Allocation-free CPU decoding of GGML Q6_K blocks (256 values / 210 bytes).
//! Layout/arithmetic follow llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
//! `dequantize_row_q6_K` / `block_q6_K` (MIT, ggml authors; ../LICENSE-GGML).
//! Every FP16 encoding is admitted, preserving consumer nonfinite policies.

use crate::f16_bits_to_f32;

pub const BLOCK_BYTES: usize = 210;
pub const BLOCK_ELEMENTS: usize = 256;

pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let base = f16_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let mut output = [0.0; BLOCK_ELEMENTS];
    for half in 0..2 {
        for lane in 0..32 {
            let low1 = block[64 * half + lane];
            let low2 = block[64 * half + lane + 32];
            let high = block[128 + 32 * half + lane];
            let quants = [
                ((low1 & 15) | ((high & 3) << 4)) as i8 - 32,
                ((low2 & 15) | (((high >> 2) & 3) << 4)) as i8 - 32,
                ((low1 >> 4) | (((high >> 4) & 3) << 4)) as i8 - 32,
                ((low2 >> 4) | (((high >> 6) & 3) << 4)) as i8 - 32,
            ];
            for (quadrant, quant) in quants.into_iter().enumerate() {
                let scale = block[192 + 8 * half + 2 * quadrant + lane / 16] as i8;
                // Preserve the C intermediate multiplication before the quant
                // multiply, including infinity times zero producing NaN.
                let scaled = base * f32::from(scale);
                output[128 * half + 32 * quadrant + lane] = scaled * f32::from(quant);
            }
        }
    }
    Ok(output)
}

/// Invalid shapes fail before output writes. Empty slices form a zero-block
/// operation; decoding needs no alignment or heap buffer.
pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("Q6_K block and output lengths do not match".into());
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
        block[..64].fill(0xa1);
        block[64..128].fill(0x4f);
        block[128..160].fill(0xe4);
        block[160..192].fill(0x1b);
        let scales = [
            -128i8, -3, -1, 0, 1, 2, 63, 127, -127, -64, -2, 1, 3, 4, 64, 126,
        ];
        for (byte, scale) in block[192..208].iter_mut().zip(scales) {
            *byte = scale as u8;
        }
        block[208..].copy_from_slice(&scale_bits.to_le_bytes());
        block
    }

    #[test]
    fn independent_expected_values_cover_signed_scales_halves_and_quadrants() {
        let output = decode_block(&known_block(0x3800)).unwrap(); // d=0.5
        // First-half quants [-31,-15,10,26]; second [31,15,-12,-28].
        // Independently calculated values for each 16-element scale group.
        let expected = [
            1984.0f32, 46.5, 7.5, -0.0, 5.0, 10.0, 819.0, 1651.0, -1968.5, -992.0, -15.0, 7.5,
            -18.0, -24.0, -896.0, -1764.0,
        ];
        for (group, expected) in output.as_chunks::<16>().0.iter().zip(expected) {
            assert!(
                group
                    .iter()
                    .all(|value| value.to_bits() == expected.to_bits())
            );
        }
    }

    #[test]
    fn single_packed_bits_map_to_exact_lanes_in_both_halves() {
        let mut block = [0u8; BLOCK_BYTES];
        block[192..208].fill(1);
        block[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
        for position in 0..128 {
            for (bit, quadrant_delta) in [(1u8, 0), (16, 2)] {
                block[position] = bit;
                let output = decode_block(&block).unwrap();
                let half = position / 64;
                let local = position % 64;
                let quadrant = local / 32 + quadrant_delta;
                let changed = 128 * half + 32 * quadrant + local % 32;
                for (element, value) in output.into_iter().enumerate() {
                    assert_eq!(value, if element == changed { -31.0 } else { -32.0 });
                }
                block[position] = 0;
            }
        }
        for position in 0..64 {
            for quadrant in 0..4 {
                block[128 + position] = 1 << (2 * quadrant);
                let output = decode_block(&block).unwrap();
                let changed = 128 * (position / 32) + 32 * quadrant + position % 32;
                for (element, value) in output.into_iter().enumerate() {
                    assert_eq!(value, if element == changed { -16.0 } else { -32.0 });
                }
                block[128 + position] = 0;
            }
        }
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
    fn unaligned_bulk_and_invalid_shapes_preserve_contract() {
        let block = known_block(0x3800);
        let mut storage = vec![0u8; 2 * BLOCK_BYTES + 16];
        let start = storage.as_ptr().align_offset(16) + 1;
        let source = &mut storage[start..start + 2 * BLOCK_BYTES];
        assert_eq!(source.as_ptr().align_offset(16), 15);
        source[..BLOCK_BYTES].copy_from_slice(&block);
        source[BLOCK_BYTES..].copy_from_slice(&block);
        let mut output = [123.0; 2 * BLOCK_ELEMENTS];
        decode_into(source, &mut output).unwrap();
        let expected = decode_block(&block).unwrap();
        for (value, expected) in output.iter().zip(expected.into_iter().cycle()) {
            assert_eq!(value.to_bits(), expected.to_bits());
        }
        assert_bad_shapes_rejected(source, &mut output);
    }
    #[test]
    fn signed_zero_preserves_signed_scale_and_quant_multiplications() {
        let signs = [
            false, false, false, true, false, false, false, false, true, true, true, false, true,
            true, true, true,
        ];
        for scale in [0x0000u16, 0x8000] {
            let output = decode_block(&known_block(scale)).unwrap();
            for (group, negative) in output.as_chunks::<16>().0.iter().zip(signs) {
                let bits = if negative ^ (scale == 0x8000) {
                    0x8000_0000
                } else {
                    0
                };
                assert!(group.iter().all(|value| value.to_bits() == bits));
            }
        }
    }

    const GROUP_NEGATIVE: [bool; 16] = [
        false, false, false, true, false, false, false, false, true, true, true, false, true, true,
        true, true,
    ];

    fn assert_nonfinite_groups(scale: u16, block: &[u8; BLOCK_BYTES]) {
        let mut output = [0.0; BLOCK_ELEMENTS];
        decode_into(block, &mut output).unwrap();
        for (index, (group, negative)) in output
            .as_chunks::<16>()
            .0
            .iter()
            .zip(GROUP_NEGATIVE)
            .enumerate()
        {
            if scale & 0x03ff != 0 || index == 3 {
                assert!(group.iter().all(|value| value.is_nan()));
            } else {
                let sign = negative ^ (scale & 0x8000 != 0);
                assert!(
                    group
                        .iter()
                        .all(|value| value.is_infinite() && value.is_sign_negative() == sign)
                );
            }
        }
    }

    fn assert_zero_factors_are_nan(block: [u8; BLOCK_BYTES]) {
        let mut zero_quant = block;
        zero_quant[..128].fill(0);
        zero_quant[128..192].fill(0xaa); // Every six-bit code is 32, hence quant zero.
        assert!(decode_block(&zero_quant).unwrap().iter().all(|value| value.is_nan()));
        let mut zero_subscale = block;
        zero_subscale[192..208].fill(0);
        assert!(decode_block(&zero_subscale).unwrap().iter().all(|value| value.is_nan()));
    }

    #[test]
    fn nonfinite_scales_zero_subscales_and_zero_quants_are_admitted() {
        for scale in [0x7c00u16, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00] {
            let block = known_block(scale);
            assert_nonfinite_groups(scale, &block);
            assert_zero_factors_are_nan(block);
        }
    }
}
