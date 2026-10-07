//! Bounded CPU decoding of GGML IQ4_NL blocks (32 values / 18 bytes).
//! Layout and codebook follow llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
//! `ggml-quants.c::dequantize_row_iq4_nl` and `ggml-common.h::kvalues_iq4nl`.
//! The table is MIT licensed by the ggml authors; see ../LICENSE-GGML.
//! Nonfinite scales are propagated, matching this preparation format's C path.

use crate::f16_bits_to_f32;

pub const BLOCK_BYTES: usize = 18;
pub const BLOCK_ELEMENTS: usize = 32;

pub(crate) const VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Decode one complete block. Every FP16 scale encoding is admitted, including
/// NaN and infinity; consumers retain responsibility for their value policy.
pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut output = [0.0; BLOCK_ELEMENTS];
    for (index, packed) in block[2..].iter().enumerate() {
        output[index] = scale * f32::from(VALUES[usize::from(packed & 15)]);
        output[index + BLOCK_ELEMENTS / 2] = scale * f32::from(VALUES[usize::from(packed >> 4)]);
    }
    Ok(output)
}

/// Decode complete blocks into an exactly sized caller-owned output slice.
/// Shape errors are rejected before any output is written. Empty slices form a
/// valid zero-block operation. No alignment requirement or heap buffer is used.
pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("IQ4_NL block and output lengths do not match".into());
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

    #[test]
    fn split_half_order_matches_independent_codebook_values() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for (index, packed) in block[2..].iter_mut().enumerate() {
            *packed = index as u8 | ((15 - index as u8) << 4);
        }
        let expected = [
            -63.5, -52.0, -41.5, -32.5, -24.5, -17.5, -11.0, -5.0, 0.5, 6.5, 12.5, 19.0, 26.5,
            34.5, 44.5, 56.5, 56.5, 44.5, 34.5, 26.5, 19.0, 12.5, 6.5, 0.5, -5.0, -11.0, -17.5,
            -24.5, -32.5, -41.5, -52.0, -63.5,
        ];
        let actual = decode_block(&block).unwrap();
        assert_eq!(actual, expected);
        let blocks = block.repeat(2);
        let mut output = [0.0; BLOCK_ELEMENTS * 2];
        decode_into(&blocks, &mut output).unwrap();
        assert_eq!(&output[..BLOCK_ELEMENTS], &expected);
        assert_eq!(&output[BLOCK_ELEMENTS..], &expected);
    }

    #[test]
    fn malformed_shapes_leave_output_untouched() {
        let blocks = [0u8; BLOCK_BYTES * 2];
        for source_len in [1, BLOCK_BYTES - 1, BLOCK_BYTES + 1, blocks.len() - 1] {
            let mut output = [123.0; BLOCK_ELEMENTS * 2];
            assert!(decode_into(&blocks[..source_len], &mut output).is_err());
            assert_eq!(output, [123.0; BLOCK_ELEMENTS * 2]);
        }
        for output_len in [
            0,
            BLOCK_ELEMENTS - 1,
            BLOCK_ELEMENTS + 1,
            BLOCK_ELEMENTS * 2,
        ] {
            let mut output = [123.0; BLOCK_ELEMENTS * 2];
            assert!(decode_into(&blocks[..BLOCK_BYTES], &mut output[..output_len]).is_err());
            assert_eq!(output, [123.0; BLOCK_ELEMENTS * 2]);
        }
        let mut output = [123.0; BLOCK_ELEMENTS];
        assert!(decode_into(&[], &mut output).is_err());
        assert_eq!(output, [123.0; BLOCK_ELEMENTS]);
        decode_into(&[], &mut []).unwrap();
    }

    #[test]
    fn signed_zero_and_nonfinite_scales_are_admitted() {
        let mut block = [0u8; BLOCK_BYTES];
        block[2..].fill(0x80); // Negative low codepoint; positive high codepoint.
        for (scale, low, high) in [(0x0000u16, 0x8000_0000, 0), (0x8000, 0, 0x8000_0000)] {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            let output = decode_block(&block).unwrap();
            assert_eq!(output[0].to_bits(), low);
            assert_eq!(output[16].to_bits(), high);
        }
        for scale in [0x7c00u16, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00] {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            let mut output = [0.0; BLOCK_ELEMENTS];
            decode_into(&block, &mut output).unwrap();
            if scale & 0x03ff == 0 {
                assert!(output.iter().all(|value| value.is_infinite()));
                assert_eq!(output[0].is_sign_negative(), scale & 0x8000 == 0);
                assert_eq!(output[16].is_sign_negative(), scale & 0x8000 != 0);
            } else {
                assert!(output.iter().all(|value| value.is_nan()));
            }
        }
    }
}
