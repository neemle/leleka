//! Allocation-free IQ3_XXS CPU decoding (98 bytes / 256 values).
//! Pinned to llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
//! `dequantize_row_iq3_xxs` and `block_iq3_xxs`; MIT, ggml authors (LICENSE-GGML).
//! Explicit LE words/table bytes match the pinned C baseline on LE hosts.
//! All FP16 encodings are admitted; consumers retain their value policy.

use crate::{
    f16_bits_to_f32,
    iq3xxs_grid::{IQ3XXS_GRID, KSIGNS_IQ2XS},
};

pub const BLOCK_BYTES: usize = 98;
pub const BLOCK_ELEMENTS: usize = 256;

pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let base = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut output = [0.0; BLOCK_ELEMENTS];
    for subblock in 0..8 {
        let at = 66 + 4 * subblock;
        let packed = u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
        let scale = base * (0.5 + (packed >> 28) as f32) * 0.5;
        for group in 0..4 {
            decode_group(block, (subblock, group), packed, scale, &mut output);
        }
    }
    Ok(output)
}

/// Eight values of subblock `at.0`, group `at.1`: two grid entries sharing one sign pattern, which is 7 bits of
/// `packed` (the subblock's sign word).
#[inline(always)]
fn decode_group(
    block: &[u8; BLOCK_BYTES],
    at: (usize, usize),
    packed: u32,
    scale: f32,
    output: &mut [f32; BLOCK_ELEMENTS],
) {
    let (subblock, group) = at;
    let signs = KSIGNS_IQ2XS[((packed >> (7 * group)) & 127) as usize];
    for half in 0..2 {
        let index = usize::from(block[2 + 8 * subblock + 2 * group + half]);
        let grid = IQ3XXS_GRID[index].to_le_bytes();
        for (lane, magnitude) in grid.into_iter().enumerate() {
            let local = 4 * half + lane;
            let sign = if signs & (1 << local) != 0 { -1.0 } else { 1.0 };
            output[32 * subblock + 8 * group + local] = scale * f32::from(magnitude) * sign;
        }
    }
}

/// Invalid shapes fail before writes. Empty input/output is a zero-block
/// operation; no alignment requirement or heap decoding buffer is used.
pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("IQ3_XXS block and output lengths do not match".into());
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
    fn pinned_grid_and_sign_bytes_match_source_digests() {
        let mut digest = Sha256::new();
        for entry in IQ3XXS_GRID {
            digest.update(entry.to_le_bytes());
        }
        assert_eq!(
            hex::encode(digest.finalize()),
            "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d"
        );
        assert_eq!(
            hex::encode(Sha256::digest(KSIGNS_IQ2XS)),
            "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31"
        );
        for code in 0..128u8 {
            assert_eq!(
                KSIGNS_IQ2XS[usize::from(code)],
                code | (((code.count_ones() & 1) as u8) << 7)
            );
        }
    }

    #[test]
    fn known_words_grid_byte_order_and_sign_fields_match_expected_values() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for pair in block[2..66].as_chunks_mut::<2>().0 {
            pair[1] = 1;
        }
        block[66..70].copy_from_slice(&[1, 1, 1, 0x11]); // Codes1/2/4/8, scale nibble1.
        block[94..98].fill(255); // Four signcodes127, scale nibble15.
        block[64] = 255;
        block[65] = 0;
        let output = decode_block(&block).unwrap();
        let expected = [
            -3.0f32, 3.0, 3.0, 3.0, 15.0, 3.0, 3.0, -3.0, 3.0, -3.0, 3.0, 3.0, 15.0, 3.0, 3.0,
            -3.0, 3.0, 3.0, -3.0, 3.0, 15.0, 3.0, 3.0, -3.0, 3.0, 3.0, 3.0, -3.0, 15.0, 3.0, 3.0,
            -3.0,
        ];
        assert_eq!(&output[..32], &expected);
        for group in output[32..224].as_chunks::<8>().0 {
            assert_eq!(group, &[1.0, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0]);
        }
        assert_eq!(
            &output[248..],
            &[-31.0, -217.0, -403.0, -480.5, -31.0, -31.0, -31.0, -31.0]
        );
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

    fn assert_sign_code(block: &mut [u8; BLOCK_BYTES], code: u32) {
        let word = code | (code << 7) | (code << 14) | (code << 21);
        for chunk in block[66..].as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        assert_signs(block, code as u8 | (((code.count_ones() & 1) as u8) << 7));
    }

    #[test]
    fn sign_codes_signed_zero_and_nonfinite_scales_are_admitted() {
        let mut block = [0u8; BLOCK_BYTES];
        for code in 0..128u32 {
            assert_sign_code(&mut block, code);
        }
        for chunk in block[66..].as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&(1u32 | (1 << 7) | (1 << 14) | (1 << 21)).to_le_bytes());
        }
        assert_scale_policy(&mut block);
    }
    #[test]
    fn unaligned_bulk_and_bad_shapes_preserve_output_contract() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut storage = vec![0u8; BLOCK_BYTES * 2 + 16];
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
