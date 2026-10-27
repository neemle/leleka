//! Bounded CPU decoding of GGML Q8_0 blocks (32 values / 34 bytes).
//! Layout/arithmetic follow llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
//! `ggml-common.h::block_q8_0` and `ggml-quants.c::dequantize_row_q8_0`.
//! Original GGML code is MIT licensed; see ../LICENSE-GGML.
//! Nonfinite scales propagate, preserving the existing preparation C path.

use crate::f16_bits_to_f32;

pub const BLOCK_BYTES: usize = 34;
pub const BLOCK_ELEMENTS: usize = 32;

/// Decode one block, retaining signed int8 conversion and C multiplication order.
/// All binary16 scale encodings are admitted, including NaN and infinity.
pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut output = [0.0; BLOCK_ELEMENTS];
    for (value, quant) in output.iter_mut().zip(&block[2..]) {
        *value = f32::from(*quant as i8) * scale;
    }
    Ok(output)
}

/// Shape errors leave all output untouched. Empty input/output is a valid
/// zero-block operation; arbitrary input alignment is supported without allocation.
pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("Q8_0 block and output lengths do not match".into());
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
    fn signed_int8_boundaries_and_lane_order_match_known_values() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2..8].copy_from_slice(&[0, 1, 127, 128, 255, 129]);
        block[33] = 42;
        let output = decode_block(&block).unwrap();
        assert_eq!(&output[..6], &[0.0, 0.5, 63.5, -64.0, -0.5, -63.5]);
        assert!(output[6..31].iter().all(|value| value.to_bits() == 0));
        assert_eq!(output[31], 21.0);
        let mut batch = [0.0; BLOCK_ELEMENTS * 2];
        decode_into(&block.repeat(2), &mut batch).unwrap();
        assert_eq!(&batch[..BLOCK_ELEMENTS], &output);
        assert_eq!(&batch[BLOCK_ELEMENTS..], &output);
    }

    #[test]
    fn malformed_shapes_reject_without_modifying_output() {
        let source = [0u8; BLOCK_BYTES * 2];
        for source_len in [1, 33, 35, 67] {
            let mut output = [123.0; BLOCK_ELEMENTS * 2];
            assert!(decode_into(&source[..source_len], &mut output).is_err());
            assert_eq!(output, [123.0; BLOCK_ELEMENTS * 2]);
        }
        for output_len in [0, 31, 33, 64] {
            let mut output = [123.0; BLOCK_ELEMENTS * 2];
            assert!(decode_into(&source[..BLOCK_BYTES], &mut output[..output_len]).is_err());
            assert_eq!(output, [123.0; BLOCK_ELEMENTS * 2]);
        }
        let mut output = [123.0; BLOCK_ELEMENTS];
        assert!(decode_into(&[], &mut output).is_err());
        assert_eq!(output, [123.0; BLOCK_ELEMENTS]);
        decode_into(&[], &mut []).unwrap();
    }

    #[test]
    fn signed_zero_and_infinity_times_zero_preserve_value_policy() {
        let mut block = [0u8; BLOCK_BYTES];
        block[3] = 255;
        block[4] = 1;
        for (scale, zero, negative, positive) in [
            (0x0000u16, 0, 0x8000_0000, 0),
            (0x8000, 0x8000_0000, 0, 0x8000_0000),
        ] {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            let output = decode_block(&block).unwrap();
            assert_eq!(output[0].to_bits(), zero);
            assert_eq!(output[1].to_bits(), negative);
            assert_eq!(output[2].to_bits(), positive);
        }
        for scale in [0x7c00u16, 0xfc00, 0x7c01, 0xfc01] {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            let output = decode_block(&block).unwrap();
            assert!(output[0].is_nan());
            if scale & 0x03ff == 0 {
                assert_eq!(
                    output[1].to_bits(),
                    if scale == 0x7c00 {
                        0xff80_0000
                    } else {
                        0x7f80_0000
                    }
                );
                assert_eq!(
                    output[2].to_bits(),
                    if scale == 0x7c00 {
                        0x7f80_0000
                    } else {
                        0xff80_0000
                    }
                );
            } else {
                assert!(output.iter().all(|value| value.is_nan()));
            }
        }
    }
}
