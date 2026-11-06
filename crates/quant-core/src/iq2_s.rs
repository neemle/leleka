//! Allocation-free IQ2_S CPU decoding (82 bytes / 256 values).
//! Pinned to llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
//! `dequantize_row_iq2_s` and `block_iq2_s`; MIT, ggml authors (LICENSE-GGML).
//! All FP16 encodings are admitted; consumers retain their value policy.

use crate::{f16_bits_to_f32, iq2s_grid::IQ2S_GRID};

pub const BLOCK_BYTES: usize = 82;
pub const BLOCK_ELEMENTS: usize = 256;

pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let base = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut output = [0.0; BLOCK_ELEMENTS];
    for subblock in 0..8 {
        let packed_scale = block[74 + subblock];
        let scales = [
            base * (0.5 + f32::from(packed_scale & 15)) * 0.25,
            base * (0.5 + f32::from(packed_scale >> 4)) * 0.25,
        ];
        for group in 0..4 {
            let low = usize::from(block[2 + 4 * subblock + group]);
            let high = usize::from((block[66 + subblock] >> (2 * group)) & 3) << 8;
            let grid = IQ2S_GRID[low | high].to_le_bytes();
            let signs = block[34 + 4 * subblock + group];
            for (lane, magnitude) in grid.into_iter().enumerate() {
                let sign = if signs & (1 << lane) != 0 { -1.0 } else { 1.0 };
                output[32 * subblock + 8 * group + lane] =
                    scales[group / 2] * f32::from(magnitude) * sign;
            }
        }
    }
    Ok(output)
}

/// Invalid shapes fail before writes. Empty input/output is a zero-block
/// operation; no alignment requirement or heap decoding buffer is used.
pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("IQ2_S block and output lengths do not match".into());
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
    use sha2::{Digest, Sha256};

    #[test]
    fn pinned_grid_little_endian_bytes_match_source_digest() {
        let mut digest = Sha256::new();
        for entry in IQ2S_GRID {
            digest.update(entry.to_le_bytes());
        }
        assert_eq!(
            hex::encode(digest.finalize()),
            "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88"
        );
    }

    #[test]
    fn known_wire_values_cover_high_grid_bits_signs_and_scale_halves() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[34..38].copy_from_slice(&[1, 128, 0x55, 0xaa]);
        block[66] = 0xe4; // Grid indices 0,256,512,768.
        block[74] = 0x20; // Scale .125 for first16, .625 for second16.
        block[81] = 0x0f; // Last subblock first16 scale3.875.
        let output = decode_block(&block).unwrap();
        let expected = [
            -1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.125, 3.125, 3.125, 3.125, 3.125, 1.0,
            3.125, -1.0, -15.625, 15.625, -26.875, 5.0, -15.625, 5.0, -5.0, 15.625, 5.0, -26.875,
            5.0, -15.625, 5.0, -5.0, 26.875, -15.625,
        ];
        assert_eq!(&output[..32], &expected);
        assert_eq!(&output[32..224], &[1.0; 192]);
        assert_eq!(&output[224..240], &[31.0; 16]);
        assert_eq!(&output[240..], &[1.0; 16]);
        block[2..34].fill(255);
        block[34..66].fill(0);
        block[66..74].fill(255);
        block[74..].fill(0);
        assert_eq!(decode_block(&block).unwrap(), [5.375; BLOCK_ELEMENTS]);
    }

    fn assert_scale_policy(block: &mut [u8; BLOCK_BYTES]) {
        for scale in [
            0x0000u16, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
        ] {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            let mut output = [0.0; BLOCK_ELEMENTS];
            decode_into(block, &mut output).unwrap();
            for (element, value) in output.into_iter().enumerate() {
                let negative = (scale & 0x8000 != 0) ^ matches!(element % 8, 0 | 7);
                if scale & 0x7c00 == 0x7c00 {
                    if scale & 0x03ff != 0 {
                        assert!(value.is_nan());
                    } else {
                        assert!(value.is_infinite());
                        assert_eq!(value.is_sign_negative(), negative);
                    }
                } else {
                    assert_eq!(value.to_bits(), if negative { 0x8000_0000 } else { 0 });
                }
            }
        }
    }

    fn assert_signs(block: &[u8; BLOCK_BYTES], signs: u8) {
        for (element, value) in decode_block(block).unwrap().into_iter().enumerate() {
            assert_eq!(value, if signs & (1 << (element % 8)) != 0 { -1.0 } else { 1.0 });
        }
    }

    #[test]
    fn raw_eight_bit_signs_signed_zero_and_nonfinite_scales_are_admitted() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for signs in 0..=u8::MAX {
            block[34..66].fill(signs);
            assert_signs(&block, signs);
        }
        block[34..66].fill(0x81);
        assert_scale_policy(&mut block);
    }
    #[test]
    fn unaligned_bulk_and_bad_shapes_preserve_output_contract() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut storage = [0u8; BLOCK_BYTES * 2 + 16];
        let start = storage.as_ptr().align_offset(16) + 1;
        let source = &mut storage[start..start + BLOCK_BYTES * 2];
        assert_eq!(source.as_ptr().align_offset(16), 15);
        source[..BLOCK_BYTES].copy_from_slice(&block);
        source[BLOCK_BYTES..].copy_from_slice(&block);
        let mut output = [123.0; BLOCK_ELEMENTS * 2];
        decode_into(source, &mut output).unwrap();
        assert_eq!(output, [1.0; BLOCK_ELEMENTS * 2]);
        for len in [0, 1, BLOCK_BYTES - 1, BLOCK_BYTES + 1, source.len() - 1] {
            output.fill(123.0);
            assert!(decode_into(&source[..len], &mut output).is_err());
            assert_eq!(output, [123.0; BLOCK_ELEMENTS * 2]);
        }
        for len in [
            0,
            BLOCK_ELEMENTS - 1,
            BLOCK_ELEMENTS + 1,
            BLOCK_ELEMENTS * 2,
        ] {
            output.fill(123.0);
            assert!(decode_into(&source[..BLOCK_BYTES], &mut output[..len]).is_err());
            assert_eq!(output, [123.0; BLOCK_ELEMENTS * 2]);
        }
        decode_into(&[], &mut []).unwrap();
    }
}
