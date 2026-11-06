//! Allocation-free CPU decoding of GGML Q2_0 blocks (64 values / 18 bytes).
//! Layout/arithmetic follow llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
//! `dequantize_row_q2_0` / `block_q2_0` (MIT, ggml authors; ../LICENSE-GGML).
//! Every FP16 encoding is admitted, preserving consumer nonfinite policies.

use crate::f16_bits_to_f32;

pub const BLOCK_BYTES: usize = 18;
pub const BLOCK_ELEMENTS: usize = 64;

pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut output = [0.0; BLOCK_ELEMENTS];
    for (element, value) in output.iter_mut().enumerate() {
        let code = (block[2 + element / 4] >> (2 * (element % 4))) & 3;
        let quant = i32::from(code) - 1;
        *value = quant as f32 * scale;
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
        return Err("Q2_0 block and output lengths do not match".into());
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
    fn independent_wire_values_are_sequential_two_bit_fields() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&[0x00, 0x38]); // 0.5
        block[2..].fill(0xe4); // 00,01,10,11 -> -1,0,1,2.
        block[3] = 0x1b; // Reverse order.
        block[17] = 0xff; // Last byte, all +2.
        let output = decode_block(&block).unwrap();
        assert_eq!(&output[..8], &[-0.5, 0.0, 0.5, 1.0, 1.0, 0.5, 0.0, -0.5]);
        for quartet in output[8..60].as_chunks::<4>().0 {
            assert_eq!(quartet, &[-0.5, 0.0, 0.5, 1.0]);
        }
        assert_eq!(&output[60..], &[1.0; 4]);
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
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..].fill(0xe4);
        let mut storage = [0u8; 2 * BLOCK_BYTES + 16];
        let start = storage.as_ptr().align_offset(16) + 1;
        let source = &mut storage[start..start + 2 * BLOCK_BYTES];
        assert_eq!(source.as_ptr().align_offset(16), 15);
        source[..BLOCK_BYTES].copy_from_slice(&block);
        source[BLOCK_BYTES..].copy_from_slice(&block);
        let mut output = [123.0; 2 * BLOCK_ELEMENTS];
        decode_into(source, &mut output).unwrap();
        for quartet in output.as_chunks::<4>().0 {
            assert_eq!(quartet, &[-1.0, 0.0, 1.0, 2.0]);
        }
        assert_bad_shapes_rejected(source, &mut output);
    }
    fn assert_signed_zero_scales(block: &mut [u8; BLOCK_BYTES]) {
        for (scale, expected) in [
            (0x0000u16, [0x8000_0000u32, 0, 0, 0]),
            (0x8000, [0, 0x8000_0000, 0x8000_0000, 0x8000_0000]),
        ] {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for quartet in decode_block(block).unwrap().as_chunks::<4>().0 {
                for (value, bits) in quartet.iter().zip(expected) {
                    assert_eq!(value.to_bits(), bits);
                }
            }
        }
    }

    fn assert_nonfinite_scales(block: &mut [u8; BLOCK_BYTES]) {
        for scale in [0x7c00u16, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00] {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            let mut output = [0.0; BLOCK_ELEMENTS];
            decode_into(block, &mut output).unwrap();
            for quartet in output.as_chunks::<4>().0 {
                if scale & 0x03ff != 0 {
                    assert!(quartet.iter().all(|v| v.is_nan()));
                } else {
                    assert!(quartet[1].is_nan()); // Infinity times quant zero.
                    for index in [0, 2, 3] {
                        assert!(quartet[index].is_infinite());
                        assert_eq!(
                            quartet[index].is_sign_negative(),
                            (scale & 0x8000 != 0) ^ (index == 0)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn signed_zero_and_nonfinite_scales_are_admitted() {
        let mut block = [0u8; BLOCK_BYTES];
        block[2..].fill(0xe4);
        assert_signed_zero_scales(&mut block);
        assert_nonfinite_scales(&mut block);
    }
}
