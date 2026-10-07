//! Pinned ggml CPU dequantization for offline model preparation. The C source
//! is built into this binary; production serving still uses the native engine.

use std::ffi::c_int;

use crate::gguf;

unsafe extern "C" {
    fn strata_ggml_block_bytes(kind: u32) -> u32;
    fn strata_ggml_dequantize(
        kind: u32,
        source: *const u8,
        destination: *mut f32,
        elements: i64,
    ) -> c_int;
}

pub fn decode_into(kind: u32, source: &[u8], destination: &mut [f32]) -> Result<(), String> {
    let (block_elements, block_bytes) =
        gguf::block_geometry(kind).ok_or_else(|| format!("unsupported GGUF source kind {kind}"))?;
    // The GGUF reader and the pinned C decoder must agree before the C code
    // can read blocks. A mismatch could otherwise read past the source slice.
    if u64::from(unsafe { strata_ggml_block_bytes(kind) }) != block_bytes {
        return Err(format!("ggml block geometry differs for GGUF kind {kind}"));
    }
    if source.is_empty()
        || !(source.len() as u64).is_multiple_of(block_bytes)
        || source.len() as u64 / block_bytes * block_elements != destination.len() as u64
    {
        return Err("GGUF dequantization block shape mismatch".into());
    }
    let elements = i64::try_from(destination.len()).map_err(|_| "GGUF chunk is too large")?;
    // ggml block structs include f16 words; guarantee their pointer alignment
    // even when a caller supplies an arbitrary byte slice.
    let mut aligned = Vec::<u128>::new();
    let pointer = if source.as_ptr().align_offset(16) == 0 {
        source.as_ptr()
    } else {
        aligned.resize(source.len().div_ceil(16), 0);
        // SAFETY: `aligned` has at least `source.len()` initialized bytes and
        // the allocations do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.as_ptr(),
                aligned.as_mut_ptr().cast::<u8>(),
                source.len(),
            );
        }
        aligned.as_ptr().cast::<u8>()
    };
    // SAFETY: all lengths and alignment are checked above; the C switch calls
    // only the pinned ggml function for this kind and fills `destination`.
    let status =
        unsafe { strata_ggml_dequantize(kind, pointer, destination.as_mut_ptr(), elements) };
    if status != 0 {
        return Err(format!(
            "ggml dequantization does not support GGUF kind {kind}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq3_s;

    #[test]
    fn pinned_ggml_block_sizes_match_gguf_geometry() {
        for kind in [
            2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 42,
        ] {
            assert_eq!(
                u64::from(unsafe { strata_ggml_block_bytes(kind) }),
                gguf::block_geometry(kind).unwrap().1,
                "kind {kind}"
            );
        }
    }

    #[test]
    fn pinned_ggml_iq3_matches_independent_rust_decoder() {
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in block[2..66].iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(3);
        }
        block[74] = 0x55;
        let mut decoded = [0.0f32; 256];
        decode_into(21, &block, &mut decoded).unwrap();
        assert_eq!(decoded, iq3_s::decode_block(&block).unwrap());
    }

    // Generated packed fields only: no model weights, captures or external RNG.
    // Each scale gets a reproducible field pattern independent of either decoder.
    fn synthetic_iq3_block(scale_bits: u16, pattern: u32) -> [u8; iq3_s::BLOCK_BYTES] {
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        let low = pattern as u8;
        let high = pattern >> 8;
        for (field, byte) in block[2..].iter_mut().enumerate() {
            // For any fixed high byte, odd multiplication, rotation and addition
            // form a bijection of all 256 low-byte values at every field position.
            let odd = (2 * field + 1) as u8;
            let salt = high
                .wrapping_mul(0x85eb_ca6b)
                .wrapping_add((field as u32).wrapping_mul(0x9e37_79b9));
            *byte = low
                .wrapping_mul(odd)
                .rotate_left((field % 8) as u32)
                .wrapping_add((salt ^ (salt >> 16)) as u8);
        }
        block
    }

    fn assert_exact_iq3_bits(block: &[u8; iq3_s::BLOCK_BYTES], case: u32) {
        let mut reference = [0.0f32; iq3_s::BLOCK_ELEMENTS];
        decode_into(21, block, &mut reference).unwrap();
        let actual = iq3_s::decode_block(block).unwrap();
        let scale_bits = u16::from_le_bytes([block[0], block[1]]);
        for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
            assert!(actual.is_finite() && reference.is_finite());
            assert_eq!(
                actual.to_bits(),
                reference.to_bits(),
                "case={case} scale_bits={scale_bits:#06x} element={element} block={block:?}"
            );
        }
    }

    #[test]
    fn pinned_ggml_iq3_matches_rust_bits_for_every_finite_fp16_scale() {
        // Exhaust all 63,488 finite binary16 encodings, including both signed
        // zeros, every subnormal/normal and both signs of the maximum finite.
        let mut low_fields = [[false; 256]; 64];
        let mut high_fields = [[false; 256]; 8];
        let mut sign_fields = [[false; 256]; 32];
        let mut scale_nibbles = [[false; 16]; 8];
        let mut grid_indexes = [false; 512];
        let mut compared = 0;
        for scale_bits in 0..=u16::MAX {
            if scale_bits & 0x7c00 == 0x7c00 {
                continue;
            }
            let block = synthetic_iq3_block(scale_bits, u32::from(scale_bits));
            assert_exact_iq3_bits(&block, u32::from(scale_bits));
            for (field, value) in block[2..66].iter().enumerate() {
                low_fields[field][usize::from(*value)] = true;
            }
            for (field, value) in block[66..74].iter().enumerate() {
                high_fields[field][usize::from(*value)] = true;
            }
            for (field, value) in block[74..106].iter().enumerate() {
                sign_fields[field][usize::from(*value)] = true;
            }
            for subblock in 0..8 {
                let nibble = (block[106 + subblock / 2] >> (4 * (subblock % 2))) & 15;
                scale_nibbles[subblock][usize::from(nibble)] = true;
                for part in 0..8 {
                    let grid = usize::from(block[2 + 8 * subblock + part])
                        | (usize::from((block[66 + subblock] >> part) & 1) << 8);
                    grid_indexes[grid] = true;
                }
            }
            compared += 1;
        }
        assert_eq!(compared, 63_488);
        assert!(low_fields.iter().flatten().all(|seen| *seen));
        assert!(high_fields.iter().flatten().all(|seen| *seen));
        assert!(sign_fields.iter().flatten().all(|seen| *seen));
        assert!(scale_nibbles.iter().flatten().all(|seen| *seen));
        assert!(grid_indexes.iter().all(|seen| *seen));
    }

    #[test]
    fn pinned_ggml_iq3_batch_bits_match_rust_with_unaligned_source() {
        let scales = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3c00,
            0xbc00, 0x7bff, 0xfbff,
        ];
        let length = scales.len() * iq3_s::BLOCK_BYTES;
        let mut storage = vec![0u8; length + 16];
        let start = storage.as_ptr().align_offset(16) + 1;
        let source = &mut storage[start..start + length];
        assert_eq!(source.as_ptr().align_offset(16), 15);
        for (number, scale) in scales.into_iter().enumerate() {
            let block = synthetic_iq3_block(scale, number as u32 + 70_000);
            source[number * iq3_s::BLOCK_BYTES..(number + 1) * iq3_s::BLOCK_BYTES]
                .copy_from_slice(&block);
        }
        let mut reference = vec![0.0f32; scales.len() * iq3_s::BLOCK_ELEMENTS];
        let mut actual = vec![0.0f32; reference.len()];
        decode_into(21, source, &mut reference).unwrap();
        iq3_s::decode_into(source, &mut actual).unwrap();
        for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
            assert_eq!(
                actual.to_bits(),
                reference.to_bits(),
                "batch element={element}"
            );
        }
    }

    #[test]
    fn independent_rust_iq3_refuses_every_nonfinite_fp16_scale() {
        // GGML may decode these; Rust's existing refusal is deliberately retained.
        let mut rejected = 0;
        for scale_bits in 0..=u16::MAX {
            if scale_bits & 0x7c00 != 0x7c00 {
                continue;
            }
            let block = synthetic_iq3_block(scale_bits, u32::from(scale_bits));
            assert_eq!(
                iq3_s::decode_block(&block).unwrap_err(),
                "IQ3_S block has a non-finite scale"
            );
            assert!(iq3_s::decode_into(&block, &mut [0.0; iq3_s::BLOCK_ELEMENTS]).is_err());
            rejected += 1;
        }
        assert_eq!(rejected, 2_048);
    }

    // Each half covers all 16 IQ4_NL codepoints for every scale. Over patterns
    // 0..256 each field additionally covers every low/high nibble combination.
    fn synthetic_iq4_block(scale_bits: u16, pattern: u32) -> [u8; 18] {
        let mut block = [0u8; 18];
        block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        for (field, byte) in block[2..].iter_mut().enumerate() {
            let low = (field as u8).wrapping_add(pattern as u8) & 15;
            let high = (15 - field as u8).wrapping_add((pattern >> 4) as u8) & 15;
            *byte = low | (high << 4);
        }
        block
    }

    #[test]
    fn pinned_ggml_iq4_matches_rust_bits_for_every_finite_fp16_scale() {
        use leleka_quant_core::iq4_nl;
        let mut packed_fields = [[false; 256]; 16];
        let mut codepoints = [[false; 16]; 32];
        let mut compared = 0;
        for scale_bits in 0..=u16::MAX {
            if scale_bits & 0x7c00 == 0x7c00 {
                continue;
            }
            let block = synthetic_iq4_block(scale_bits, u32::from(scale_bits));
            let mut reference = [0.0; iq4_nl::BLOCK_ELEMENTS];
            decode_into(20, &block, &mut reference).unwrap();
            let actual = iq4_nl::decode_block(&block).unwrap();
            let mut low_seen = [false; 16];
            let mut high_seen = [false; 16];
            for (field, byte) in block[2..].iter().enumerate() {
                packed_fields[field][usize::from(*byte)] = true;
                codepoints[field][usize::from(byte & 15)] = true;
                codepoints[field + 16][usize::from(byte >> 4)] = true;
                low_seen[usize::from(byte & 15)] = true;
                high_seen[usize::from(byte >> 4)] = true;
            }
            assert!(low_seen.into_iter().all(|seen| seen));
            assert!(high_seen.into_iter().all(|seen| seen));
            for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
                assert!(actual.is_finite() && reference.is_finite());
                assert_eq!(
                    actual.to_bits(),
                    reference.to_bits(),
                    "IQ4_NL scale={scale_bits:#06x} element={element} block={block:?}"
                );
            }
            compared += 1;
        }
        assert_eq!(compared, 63_488);
        assert!(packed_fields.iter().flatten().all(|seen| *seen));
        assert!(codepoints.iter().flatten().all(|seen| *seen));
    }

    #[test]
    fn pinned_ggml_iq4_batch_bits_match_rust_with_unaligned_source() {
        use leleka_quant_core::iq4_nl;
        let scales = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3c00,
            0xbc00, 0x7bff, 0xfbff,
        ];
        let length = scales.len() * iq4_nl::BLOCK_BYTES;
        let mut storage = vec![0u8; length + 16];
        let start = storage.as_ptr().align_offset(16) + 1;
        let source = &mut storage[start..start + length];
        assert_eq!(source.as_ptr().align_offset(16), 15);
        for (number, scale) in scales.into_iter().enumerate() {
            source[number * iq4_nl::BLOCK_BYTES..(number + 1) * iq4_nl::BLOCK_BYTES]
                .copy_from_slice(&synthetic_iq4_block(scale, number as u32 + 70_000));
        }
        let mut actual = vec![0.0; scales.len() * iq4_nl::BLOCK_ELEMENTS];
        let mut reference = vec![0.0; actual.len()];
        decode_into(20, source, &mut reference).unwrap();
        iq4_nl::decode_into(source, &mut actual).unwrap();
        for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
            assert_eq!(
                actual.to_bits(),
                reference.to_bits(),
                "IQ4_NL batch element={element}"
            );
        }
    }

    #[test]
    fn pinned_ggml_iq4_nonfinite_classification_matches_rust_without_refusal() {
        use leleka_quant_core::iq4_nl;
        let mut compared = 0;
        for scale_bits in 0..=u16::MAX {
            if scale_bits & 0x7c00 != 0x7c00 {
                continue;
            }
            let block = synthetic_iq4_block(scale_bits, u32::from(scale_bits));
            let mut reference = [0.0; iq4_nl::BLOCK_ELEMENTS];
            let mut actual = [0.0; iq4_nl::BLOCK_ELEMENTS];
            decode_into(20, &block, &mut reference).unwrap();
            iq4_nl::decode_into(&block, &mut actual).unwrap();
            let single = iq4_nl::decode_block(&block).unwrap();
            for (element, ((actual, single), reference)) in
                actual.iter().zip(&single).zip(&reference).enumerate()
            {
                if scale_bits & 0x03ff == 0 {
                    assert!(actual.is_infinite() && reference.is_infinite());
                    assert_eq!(actual.to_bits(), reference.to_bits());
                    assert_eq!(single.to_bits(), reference.to_bits());
                } else {
                    // No cross-platform NaN payload/sign contract is inferred
                    // from classification. Neither decoder refuses these scales.
                    assert!(
                        actual.is_nan() && single.is_nan() && reference.is_nan(),
                        "IQ4_NL nonfinite scale={scale_bits:#06x} element={element}"
                    );
                }
            }
            compared += 1;
        }
        assert_eq!(compared, 2_048);
    }

    #[test]
    fn q8_0_and_q2_0_match_known_block_values() {
        let mut q8 = [0u8; 34];
        q8[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in q8[2..].iter_mut().enumerate() {
            *byte = (index as i8 - 16) as u8;
        }
        let mut values = [0.0f32; 32];
        decode_into(8, &q8, &mut values).unwrap();
        assert_eq!(values[0], -16.0);
        assert_eq!(values[31], 15.0);

        let mut q2 = [0u8; 18];
        q2[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut values = [0.0f32; 64];
        decode_into(42, &q2, &mut values).unwrap();
        assert!(values.iter().all(|value| *value == -1.0));
    }

    fn q8_corpus(scale: u16) -> [u8; 8 * 34] {
        let mut source = [0u8; 8 * 34];
        for (group, block) in source.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (position, byte) in block[2..].iter_mut().enumerate() {
                *byte = (group as u8 * 32 + position as u8).wrapping_add(scale as u8);
            }
        }
        source
    }

    #[test]
    fn pinned_ggml_q8_matches_rust_bits_for_every_finite_scale_and_signed_codepoint() {
        use leleka_quant_core::q8_0;
        let mut position_codes = [[false; 256]; 32];
        let mut compared = 0;
        for scale in 0..=u16::MAX {
            if scale & 0x7c00 == 0x7c00 {
                continue;
            }
            let source = q8_corpus(scale);
            let mut reference = [0.0; 256];
            let mut actual = [0.0; 256];
            decode_into(8, &source, &mut reference).unwrap();
            q8_0::decode_into(&source, &mut actual).unwrap();
            let mut scale_codes = [false; 256];
            for block in source.as_chunks::<34>().0 {
                for (position, code) in block[2..].iter().enumerate() {
                    position_codes[position][usize::from(*code)] = true;
                    scale_codes[usize::from(*code)] = true;
                }
            }
            assert!(scale_codes.into_iter().all(|seen| seen));
            for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
                assert!(actual.is_finite() && reference.is_finite());
                assert_eq!(
                    actual.to_bits(),
                    reference.to_bits(),
                    "Q8_0 scale={scale:#06x} element={element}"
                );
            }
            compared += 1;
        }
        assert_eq!(compared, 63_488);
        assert!(position_codes.iter().flatten().all(|seen| *seen));
    }

    #[test]
    fn pinned_ggml_q8_nonfinite_including_zero_matches_rust_classification_and_inf_signs() {
        use leleka_quant_core::q8_0;
        let mut compared = 0;
        for scale in 0..=u16::MAX {
            if scale & 0x7c00 != 0x7c00 {
                continue;
            }
            let source = q8_corpus(scale);
            let mut reference = [0.0; 256];
            let mut actual = [0.0; 256];
            decode_into(8, &source, &mut reference).unwrap();
            q8_0::decode_into(&source, &mut actual).unwrap();
            let mut nan_count = 0;
            for (actual, reference) in actual.iter().zip(&reference) {
                if reference.is_nan() {
                    assert!(actual.is_nan());
                    nan_count += 1;
                } else {
                    assert!(actual.is_infinite() && reference.is_infinite());
                    assert_eq!(actual.to_bits(), reference.to_bits());
                }
            }
            assert_eq!(nan_count, if scale & 0x03ff == 0 { 1 } else { 256 });
            compared += 1;
        }
        assert_eq!(compared, 2_048);
    }

    fn iq4xs_corpus(scale: u16, group: usize) -> [u8; 136] {
        let mut block = [0u8; 136];
        block[..2].copy_from_slice(&scale.to_le_bytes());
        let mut high = 0u16;
        for subblock in 0..8 {
            let six = (group * 8 + subblock + usize::from(scale)) & 63;
            block[4 + subblock / 2] |= ((six & 15) as u8) << (4 * (subblock % 2));
            high |= ((six >> 4) as u16) << (2 * subblock);
            for position in 0..16 {
                let low = (position + usize::from(scale) + group) & 15;
                let upper = (15 - position + (usize::from(scale) >> 4) + group) & 15;
                block[8 + subblock * 16 + position] = low as u8 | ((upper as u8) << 4);
            }
        }
        block[2..4].copy_from_slice(&high.to_le_bytes());
        block
    }

    #[test]
    fn pinned_ggml_iq4xs_matches_rust_bits_for_every_finite_scale_subscale_and_codepoint() {
        use leleka_quant_core::iq4_xs;
        let mut subscales = [[false; 64]; 8];
        let mut packed_fields = [[false; 256]; 128];
        let mut codepoints = [[false; 16]; 256];
        let mut compared = 0;
        for scale in 0..=u16::MAX {
            if scale & 0x7c00 == 0x7c00 {
                continue;
            }
            let mut scale_subscales = [false; 64];
            for group in 0..8 {
                let block = iq4xs_corpus(scale, group);
                let high = u16::from_le_bytes([block[2], block[3]]);
                for subblock in 0..8 {
                    let six = usize::from((block[4 + subblock / 2] >> (4 * (subblock % 2))) & 15)
                        | (usize::from((high >> (2 * subblock)) & 3) << 4);
                    subscales[subblock][six] = true;
                    scale_subscales[six] = true;
                    let mut low_seen = [false; 16];
                    let mut high_seen = [false; 16];
                    for position in 0..16 {
                        let field = subblock * 16 + position;
                        let packed = block[8 + field];
                        packed_fields[field][usize::from(packed)] = true;
                        codepoints[subblock * 32 + position][usize::from(packed & 15)] = true;
                        codepoints[subblock * 32 + position + 16][usize::from(packed >> 4)] = true;
                        low_seen[usize::from(packed & 15)] = true;
                        high_seen[usize::from(packed >> 4)] = true;
                    }
                    assert!(low_seen.into_iter().all(|seen| seen));
                    assert!(high_seen.into_iter().all(|seen| seen));
                }
                let mut reference = [0.0; iq4_xs::BLOCK_ELEMENTS];
                decode_into(23, &block, &mut reference).unwrap();
                let actual = iq4_xs::decode_block(&block).unwrap();
                for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
                    assert!(actual.is_finite() && reference.is_finite());
                    assert_eq!(
                        actual.to_bits(),
                        reference.to_bits(),
                        "IQ4_XS scale={scale:#06x} group={group} element={element}"
                    );
                }
            }
            assert!(scale_subscales.into_iter().all(|seen| seen));
            compared += 1;
        }
        assert_eq!(compared, 63_488);
        assert!(subscales.iter().flatten().all(|seen| *seen));
        assert!(packed_fields.iter().flatten().all(|seen| *seen));
        assert!(codepoints.iter().flatten().all(|seen| *seen));
    }

    #[test]
    fn pinned_ggml_iq4xs_nonfinite_and_zero_subscale_match_rust_classification_and_inf_signs() {
        use leleka_quant_core::iq4_xs;
        let mut zero_positions = [false; 8];
        let mut compared = 0;
        for scale in 0..=u16::MAX {
            if scale & 0x7c00 != 0x7c00 {
                continue;
            }
            let mut nan_count = 0;
            for group in 0..8 {
                let block = iq4xs_corpus(scale, group);
                let mut reference = [0.0; iq4_xs::BLOCK_ELEMENTS];
                let mut actual = [0.0; iq4_xs::BLOCK_ELEMENTS];
                decode_into(23, &block, &mut reference).unwrap();
                iq4_xs::decode_into(&block, &mut actual).unwrap();
                let high = u16::from_le_bytes([block[2], block[3]]);
                for subblock in 0..8 {
                    let six = ((block[4 + subblock / 2] >> (4 * (subblock % 2))) & 15)
                        | (((high >> (2 * subblock)) & 3) as u8) << 4;
                    zero_positions[subblock] |= six == 32;
                }
                for (actual, reference) in actual.iter().zip(&reference) {
                    if reference.is_nan() {
                        assert!(actual.is_nan());
                        nan_count += 1;
                    } else {
                        assert!(actual.is_infinite() && reference.is_infinite());
                        assert_eq!(actual.to_bits(), reference.to_bits());
                    }
                }
            }
            assert_eq!(nan_count, if scale & 0x03ff == 0 { 32 } else { 2048 });
            compared += 1;
        }
        assert_eq!(compared, 2_048);
        assert!(zero_positions.into_iter().all(|seen| seen));
    }

    #[test]
    fn pinned_ggml_q8_and_iq4xs_unaligned_batches_match_rust_bits() {
        use leleka_quant_core::{iq4_xs, q8_0};
        for (kind, block_bytes, elements) in [
            (8, q8_0::BLOCK_BYTES, q8_0::BLOCK_ELEMENTS),
            (23, iq4_xs::BLOCK_BYTES, iq4_xs::BLOCK_ELEMENTS),
        ] {
            let scales = [
                0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555,
                0x3c00, 0xbc00, 0x7bff, 0xfbff,
            ];
            let mut storage = vec![0u8; scales.len() * block_bytes + 16];
            let start = storage.as_ptr().align_offset(16) + 1;
            let source = &mut storage[start..start + scales.len() * block_bytes];
            assert_eq!(source.as_ptr().align_offset(16), 15);
            for (number, scale) in scales.into_iter().enumerate() {
                let destination = &mut source[number * block_bytes..(number + 1) * block_bytes];
                if kind == 8 {
                    destination.copy_from_slice(&q8_corpus(scale)[..34]);
                } else {
                    destination.copy_from_slice(&iq4xs_corpus(scale, number % 8));
                }
            }
            let mut reference = vec![0.0; scales.len() * elements];
            let mut actual = vec![0.0; reference.len()];
            decode_into(kind, source, &mut reference).unwrap();
            if kind == 8 {
                q8_0::decode_into(source, &mut actual).unwrap();
            } else {
                iq4_xs::decode_into(source, &mut actual).unwrap();
            }
            for (actual, reference) in actual.iter().zip(&reference) {
                assert_eq!(actual.to_bits(), reference.to_bits());
            }
        }
    }

    // Independent packed fixtures: all expectations come from the pinned C oracle,
    // never from the Rust decoder/helper or a generated Rust value table.
    fn synthetic_k_block(kind: u32, d: u16, dmin: u16, pattern: u32) -> Vec<u8> {
        let bytes = if kind == 12 { 144 } else { 176 };
        let mut block = vec![0u8; bytes];
        block[..2].copy_from_slice(&d.to_le_bytes());
        block[2..4].copy_from_slice(&dmin.to_le_bytes());
        for (position, byte) in block[4..16].iter_mut().enumerate() {
            *byte = (pattern as u8)
                .wrapping_mul((position * 2 + 1) as u8)
                .rotate_left((position % 8) as u32)
                .wrapping_add((pattern >> 8) as u8);
        }
        let quant_start = if kind == 12 { 16 } else { 48 };
        for pair in 0..4 {
            for lane in 0..32 {
                let low = (lane + pattern as usize + pair) & 15;
                let high = (31 - lane + (pattern as usize >> 4) + pair) & 15;
                block[quant_start + pair * 32 + lane] = low as u8 | ((high as u8) << 4);
            }
        }
        if kind == 13 {
            for (lane, byte) in block[16..48].iter_mut().enumerate() {
                *byte = (pattern >> 8) as u8 ^ if lane >= 16 { 0xff } else { 0 };
            }
        }
        block
    }

    fn assert_k_c_reference(kind: u32, block: &[u8], finite: bool) -> [f32; 256] {
        use leleka_quant_core::{q4_k, q5_k};
        let mut reference = [0.0; 256];
        decode_into(kind, block, &mut reference).unwrap();
        let actual = match kind {
            12 => q4_k::decode_block(block.try_into().unwrap()).unwrap(),
            13 => q5_k::decode_block(block.try_into().unwrap()).unwrap(),
            _ => unreachable!(),
        };
        for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
            if finite {
                assert!(actual.is_finite() && reference.is_finite());
            }
            if reference.is_nan() {
                assert!(
                    actual.is_nan(),
                    "kind={kind} element={element} block={block:?}"
                );
            } else {
                assert_eq!(
                    actual.to_bits(),
                    reference.to_bits(),
                    "kind={kind} element={element} block={block:?}"
                );
            }
        }
        actual
    }

    #[test]
    fn pinned_ggml_q4_q5_k_exhaust_each_finite_fp16_scale_role_separately() {
        for kind in [12, 13] {
            for vary_min in [false, true] {
                let mut compared = 0;
                for bits in 0..=u16::MAX {
                    if bits & 0x7c00 == 0x7c00 {
                        continue;
                    }
                    let (d, dmin) = if vary_min {
                        (0xbc00, bits)
                    } else {
                        (bits, 0x3800)
                    };
                    let block = synthetic_k_block(kind, d, dmin, u32::from(bits));
                    assert_k_c_reference(kind, &block, true);
                    compared += 1;
                }
                assert_eq!(compared, 63_488, "kind={kind} min_role={vary_min}");
            }
        }
    }

    #[test]
    fn pinned_ggml_q4_q5_k_packed_fields_and_subscale_positions_match_rust_bits() {
        for kind in [12, 13] {
            let mut packed_scales = [[false; 256]; 12];
            let mut scales = [[false; 64]; 8];
            let mut minima = [[false; 64]; 8];
            let mut packed_quants = [[false; 256]; 128];
            let mut high_bytes = [[false; 256]; 32];
            let mut codes = [[false; 32]; 256];
            let quant_start = if kind == 12 { 16 } else { 48 };
            for pattern in 0..=u16::MAX {
                let block = synthetic_k_block(kind, 0x3555, 0xb800, u32::from(pattern));
                assert_k_c_reference(kind, &block, true);
                for (position, byte) in block[4..16].iter().enumerate() {
                    packed_scales[position][usize::from(*byte)] = true;
                }
                for subblock in 0..8 {
                    let (scale, minimum) = if subblock < 4 {
                        (block[4 + subblock] & 63, block[8 + subblock] & 63)
                    } else {
                        (
                            (block[8 + subblock] & 15) | ((block[subblock] >> 6) << 4),
                            (block[8 + subblock] >> 4) | ((block[4 + subblock] >> 6) << 4),
                        )
                    };
                    scales[subblock][usize::from(scale)] = true;
                    minima[subblock][usize::from(minimum)] = true;
                }
                for pair in 0..4 {
                    let mut low_seen = [false; 32];
                    let mut high_seen = [false; 32];
                    for lane in 0..32 {
                        let field = pair * 32 + lane;
                        let packed = block[quant_start + field];
                        packed_quants[field][usize::from(packed)] = true;
                        let high = if kind == 13 { block[16 + lane] } else { 0 };
                        if kind == 13 {
                            high_bytes[lane][usize::from(high)] = true;
                        }
                        let low_code =
                            (packed & 15) | if high & (1 << (pair * 2)) != 0 { 16 } else { 0 };
                        let high_code =
                            (packed >> 4) | if high & (2 << (pair * 2)) != 0 { 16 } else { 0 };
                        codes[pair * 64 + lane][usize::from(low_code)] = true;
                        codes[pair * 64 + lane + 32][usize::from(high_code)] = true;
                        low_seen[usize::from(low_code)] = true;
                        high_seen[usize::from(high_code)] = true;
                    }
                    let limit = if kind == 12 { 16 } else { 32 };
                    assert!(low_seen[..limit].iter().all(|seen| *seen));
                    assert!(high_seen[..limit].iter().all(|seen| *seen));
                }
            }
            assert!(packed_scales.iter().flatten().all(|seen| *seen));
            assert!(scales.iter().flatten().all(|seen| *seen));
            assert!(minima.iter().flatten().all(|seen| *seen));
            assert!(packed_quants.iter().flatten().all(|seen| *seen));
            let limit = if kind == 12 { 16 } else { 32 };
            assert!(
                codes
                    .iter()
                    .all(|position| position[..limit].iter().all(|seen| *seen))
            );
            if kind == 13 {
                assert!(high_bytes.iter().flatten().all(|seen| *seen));
            }
        }
    }

    #[test]
    fn pinned_ggml_q4_q5_k_joint_finite_edges_and_exact_cancellation_match_rust_bits() {
        let edges = [
            0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555,
            0x3800, 0xb800, 0x3bff, 0xbbff, 0x3c00, 0xbc00, 0x3c01, 0xbc01, 0x7bff, 0xfbff,
        ];
        for kind in [12, 13] {
            for (left, d) in edges.into_iter().enumerate() {
                for (right, dmin) in edges.into_iter().enumerate() {
                    let block =
                        synthetic_k_block(kind, d, dmin, (left * 257 + right * 65_537) as u32);
                    assert_k_c_reference(kind, &block, true);
                }
            }
            for d in edges {
                let mut block = synthetic_k_block(kind, d, d, 0);
                block[4..12].fill(1);
                block[12..16].fill(0x11);
                let quant_start = if kind == 12 { 16 } else { 48 };
                if kind == 13 {
                    block[16..48].fill(0);
                }
                block[quant_start..].fill(0x11);
                let actual = assert_k_c_reference(kind, &block, true);
                assert!(actual.iter().all(|value| value.to_bits() == 0));
            }
        }
    }

    #[test]
    fn pinned_ggml_q4_q5_k_nonfinite_scale_roles_and_joint_edges_preserve_c_values() {
        let special = [
            0x0000u16, 0x8000, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe00,
        ];
        for kind in [12, 13] {
            for vary_min in [false, true] {
                let mut compared = 0;
                for bits in 0..=u16::MAX {
                    if bits & 0x7c00 != 0x7c00 {
                        continue;
                    }
                    let (d, dmin) = if vary_min {
                        (0x3c00, bits)
                    } else {
                        (bits, 0xbc00)
                    };
                    let mut block = synthetic_k_block(kind, d, dmin, u32::from(bits));
                    assert_k_c_reference(kind, &block, false);
                    // Explicit all-zero packed scale/minimum/quant values exercise
                    // Inf*zero and downstream subtraction instead of assuming Inf.
                    block[4..].fill(0);
                    assert_k_c_reference(kind, &block, false);
                    compared += 1;
                }
                assert_eq!(compared, 2_048);
            }
            for (left, d) in special.into_iter().enumerate() {
                for (right, dmin) in special.into_iter().enumerate() {
                    let block =
                        synthetic_k_block(kind, d, dmin, (left * 257 + right * 65_537) as u32);
                    assert_k_c_reference(kind, &block, false);
                }
            }
        }
    }

    #[test]
    fn pinned_ggml_q4_q5_k_aligned_unaligned_bulk_and_shape_contracts_match_rust() {
        use leleka_quant_core::{q4_k, q5_k};
        let edges = [
            0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555,
            0x3800, 0xb800, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
        ];
        for (kind, block_bytes) in [(12, q4_k::BLOCK_BYTES), (13, q5_k::BLOCK_BYTES)] {
            for unaligned in [false, true] {
                let mut storage = vec![0u8; edges.len() * block_bytes + 16];
                let start = storage.as_ptr().align_offset(16) + usize::from(unaligned);
                let source = &mut storage[start..start + edges.len() * block_bytes];
                assert_eq!(
                    source.as_ptr().align_offset(16),
                    if unaligned { 15 } else { 0 }
                );
                for (number, d) in edges.into_iter().enumerate() {
                    source[number * block_bytes..(number + 1) * block_bytes].copy_from_slice(
                        &synthetic_k_block(
                            kind,
                            d,
                            edges[(number * 7 + 3) % edges.len()],
                            number as u32 * 65_537,
                        ),
                    );
                }
                let mut reference = vec![0.0; edges.len() * 256];
                let mut actual = vec![0.0; reference.len()];
                decode_into(kind, source, &mut reference).unwrap();
                if kind == 12 {
                    q4_k::decode_into(source, &mut actual).unwrap();
                } else {
                    q5_k::decode_into(source, &mut actual).unwrap();
                }
                for (actual, reference) in actual.iter().zip(&reference) {
                    assert_eq!(actual.to_bits(), reference.to_bits());
                }
                for (input_len, output_len) in [
                    (source.len() - 1, actual.len()),
                    (source.len(), actual.len() - 1),
                    (source.len(), actual.len() + 1),
                ] {
                    let mut output = vec![123.0; output_len];
                    let result = if kind == 12 {
                        q4_k::decode_into(&source[..input_len], &mut output)
                    } else {
                        q5_k::decode_into(&source[..input_len], &mut output)
                    };
                    assert!(result.is_err());
                    assert!(output.iter().all(|value| *value == 123.0));
                    assert!(decode_into(kind, &source[..input_len], &mut output).is_err());
                    assert!(output.iter().all(|value| *value == 123.0));
                }
            }
        }
    }

    // The field generator does not call either Rust decoder or its unpack helper.
    fn synthetic_q6_q2_block(kind: u32, bits: u16, pattern: u32) -> Vec<u8> {
        if kind == 42 {
            let mut block = vec![0u8; 18];
            block[..2].copy_from_slice(&bits.to_le_bytes());
            for (lane, byte) in block[2..].iter_mut().enumerate() {
                for field in 0..4 {
                    *byte |= (((pattern as usize + lane + field) & 3) as u8) << (field * 2);
                }
            }
            block
        } else {
            assert_eq!(kind, 14);
            let mut block = vec![0u8; 210];
            block[208..].copy_from_slice(&bits.to_le_bytes());
            for scale in 0..16 {
                block[192 + scale] = (pattern >> 6) as u8;
                block[192 + scale] = block[192 + scale].wrapping_add((scale * 17) as u8);
            }
            for half in 0..2 {
                for quadrant in 0..4 {
                    for lane in 0..32 {
                        let position = half * 128 + quadrant * 32 + lane;
                        let code = ((pattern as usize + position * 13) & 63) as u8;
                        let low_index = half * 64 + (quadrant % 2) * 32 + lane;
                        block[low_index] |= (code & 15) << ((quadrant / 2) * 4);
                        block[128 + half * 32 + lane] |= (code >> 4) << (quadrant * 2);
                    }
                }
            }
            block
        }
    }

    fn rust_q6_q2_into(kind: u32, source: &[u8], output: &mut [f32]) -> Result<(), String> {
        if kind == 14 {
            leleka_quant_core::q6_k::decode_into(source, output)
        } else {
            assert_eq!(kind, 42);
            leleka_quant_core::q2_0::decode_into(source, output)
        }
    }

    fn assert_q6_q2_c_bits(kind: u32, source: &[u8], finite: bool) {
        let (elements, bytes) = gguf::block_geometry(kind).unwrap();
        let mut expected = vec![0.0; source.len() / bytes as usize * elements as usize];
        let mut actual = vec![0.0; expected.len()];
        decode_into(kind, source, &mut expected).unwrap();
        rust_q6_q2_into(kind, source, &mut actual).unwrap();
        for (position, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            if finite {
                assert!(actual.is_finite() && expected.is_finite());
            }
            if expected.is_nan() {
                assert!(actual.is_nan(), "kind {kind} position {position}");
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "kind {kind} position {position}"
                );
            }
        }
    }

    #[test]
    fn pinned_ggml_q6_q2_all_finite_fp16_scales_match_exact_c_bits() {
        let mut scales = 0;
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 == 0x7c00 {
                continue;
            }
            assert_q6_q2_c_bits(14, &synthetic_q6_q2_block(14, bits, u32::from(bits)), true);
            // Four blocks exercise every Q2 code at every consecutive output position.
            for pattern in 0..4 {
                assert_q6_q2_c_bits(42, &synthetic_q6_q2_block(42, bits, pattern), true);
            }
            scales += 1;
        }
        assert_eq!(scales, 63_488);
    }

    #[test]
    fn pinned_ggml_q6_signed_subscale_quant_pairs_cover_every_output_position() {
        let mut pairs = vec![vec![false; 256 * 64]; 256];
        for pattern in 0..16_384u32 {
            let block = synthetic_q6_q2_block(14, 0xb555, pattern);
            assert_q6_q2_c_bits(14, &block, true);
            for (position, seen) in pairs.iter_mut().enumerate() {
                let half = position / 128;
                let quadrant = position % 128 / 32;
                let lane = position % 32;
                let low = block[half * 64 + (quadrant % 2) * 32 + lane];
                let high = block[128 + half * 32 + lane];
                let code =
                    ((low >> ((quadrant / 2) * 4)) & 15) | (((high >> (quadrant * 2)) & 3) << 4);
                let scale = block[192 + half * 8 + quadrant * 2 + lane / 16];
                seen[usize::from(scale) * 64 + usize::from(code)] = true;
            }
        }
        for (position, seen) in pairs.iter().enumerate() {
            assert!(
                seen.iter().all(|value| *value),
                "half/quadrant/lane position {position}"
            );
        }
    }

    #[test]
    fn pinned_ggml_q6_q2_raw_fields_cover_all_bytes_and_q2_consecutive_codes() {
        for kind in [14, 42] {
            let (elements, bytes) = gguf::block_geometry(kind).unwrap();
            let fields = if kind == 14 { 208 } else { 16 };
            let start = if kind == 14 { 0 } else { 2 };
            let mut raw_seen = vec![[false; 256]; fields];
            let mut codes_seen = vec![[false; 4]; 64];
            for pattern in 0..=u8::MAX {
                let mut block = vec![0u8; bytes as usize];
                let header = if kind == 14 { 208 } else { 0 };
                block[header..header + 2].copy_from_slice(&0x3555u16.to_le_bytes());
                for field in 0..fields {
                    let byte = pattern
                        .wrapping_mul((field * 2 + 1) as u8)
                        .rotate_left((field % 8) as u32)
                        .wrapping_add((field * 19) as u8);
                    block[start + field] = byte;
                    raw_seen[field][usize::from(byte)] = true;
                }
                if kind == 42 {
                    for (position, seen) in codes_seen.iter_mut().enumerate() {
                        let code = (block[2 + position / 4] >> ((position % 4) * 2)) & 3;
                        seen[usize::from(code)] = true;
                    }
                }
                assert_q6_q2_c_bits(kind, &block, true);
            }
            assert!(raw_seen.iter().all(|seen| seen.iter().all(|value| *value)));
            if kind == 42 {
                assert_eq!(elements, 64);
                assert!(
                    codes_seen
                        .iter()
                        .all(|seen| seen.iter().all(|value| *value))
                );
            }
        }
    }

    #[test]
    fn pinned_ggml_q6_q2_all_nonfinite_headers_and_zero_factors_preserve_c_values() {
        let mut headers = 0;
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 != 0x7c00 {
                continue;
            }
            let mut block = synthetic_q6_q2_block(14, bits, u32::from(bits));
            assert_q6_q2_c_bits(14, &block, false);
            // Zero subscale and zero signed quant independently reach Inf*zero.
            block[192..208].fill(0);
            assert_q6_q2_c_bits(14, &block, false);
            block[192..208].fill(1);
            block[..128].fill(0);
            block[128..192].fill(0xaa); // each high field 2, low 0 -> signed quant 0
            assert_q6_q2_c_bits(14, &block, false);
            for pattern in 0..4 {
                assert_q6_q2_c_bits(42, &synthetic_q6_q2_block(42, bits, pattern), false);
            }
            headers += 1;
        }
        assert_eq!(headers, 2048);
    }

    #[test]
    fn pinned_ggml_q6_q2_aligned_unaligned_bulk_and_shape_sentinels_match() {
        let edges = [
            0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555,
            0x3800, 0xb800, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
        ];
        for kind in [14, 42] {
            let (elements, bytes) = gguf::block_geometry(kind).unwrap();
            let bytes = bytes as usize;
            for unaligned in [false, true] {
                let mut storage = vec![0; edges.len() * bytes + 16];
                let start = storage.as_ptr().align_offset(16) + usize::from(unaligned);
                let source = &mut storage[start..start + edges.len() * bytes];
                assert_eq!(
                    source.as_ptr().align_offset(16),
                    if unaligned { 15 } else { 0 }
                );
                for (number, bits) in edges.into_iter().enumerate() {
                    source[number * bytes..(number + 1) * bytes]
                        .copy_from_slice(&synthetic_q6_q2_block(kind, bits, number as u32 * 257));
                }
                assert_q6_q2_c_bits(kind, source, true);
                let outputs = edges.len() * elements as usize;
                for (input_len, output_len) in [
                    (0, outputs),
                    (source.len() - 1, outputs),
                    (source.len(), outputs - 1),
                    (source.len(), outputs + 1),
                ] {
                    let mut output = vec![123.0; output_len];
                    assert!(rust_q6_q2_into(kind, &source[..input_len], &mut output).is_err());
                    assert!(output.iter().all(|value| *value == 123.0));
                    assert!(decode_into(kind, &source[..input_len], &mut output).is_err());
                    assert!(output.iter().all(|value| *value == 123.0));
                }
            }
        }
    }

    fn pinned_c_table_bytes(name: &str, count: usize, width: usize) -> Vec<u8> {
        let source = include_str!("../third_party/ggml/ggml-common.h");
        let marker = format!(", {name}, {count})");
        let body = source
            .split_once(&marker)
            .unwrap()
            .1
            .split_once("GGML_TABLE_END()")
            .unwrap()
            .0;
        let values: Vec<u64> = body
            .split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(|v| {
                if let Some(hex) = v.strip_prefix("0x") {
                    u64::from_str_radix(hex, 16).unwrap()
                } else {
                    v.parse().unwrap()
                }
            })
            .collect();
        assert_eq!(values.len(), count);
        values
            .iter()
            .flat_map(|value| value.to_le_bytes()[..width].to_vec())
            .collect()
    }

    #[test]
    fn pinned_c_iq2s_iq3xxs_complete_grid_sign_and_mask_bytes_match_port_provenance() {
        use sha2::{Digest, Sha256};
        for (name, count, width, digest) in [
            (
                "iq2s_grid",
                1024,
                8,
                "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88",
            ),
            (
                "iq3xxs_grid",
                256,
                4,
                "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d",
            ),
            (
                "ksigns_iq2xs",
                128,
                1,
                "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31",
            ),
            (
                "kmask_iq2xs",
                8,
                1,
                "5ac9831b2e30eb285ef34f8501620f878432d5c04331ad1ae47f977a83ba41a5",
            ),
        ] {
            let bytes = pinned_c_table_bytes(name, count, width);
            assert_eq!(hex::encode(Sha256::digest(&bytes)), digest);
            if name.ends_with("_grid") {
                assert!(bytes.iter().all(|value| *value != 0));
            }
        }
    }

    // Independently pack wire fields; neither decoder nor its tables/helpers generate inputs.
    fn synthetic_iq2s_iq3xxs_block(kind: u32, bits: u16, pattern: usize) -> Vec<u8> {
        let mut block = vec![0u8; if kind == 22 { 82 } else { 98 }];
        block[..2].copy_from_slice(&bits.to_le_bytes());
        if kind == 22 {
            for group in 0..32 {
                let grid = (pattern + group * 17) & 1023;
                block[2 + group] = grid as u8;
                block[66 + group / 4] |= ((grid >> 8) as u8) << ((group % 4) * 2);
                block[34 + group] = (pattern + group * 29) as u8;
            }
            for subblock in 0..8 {
                block[74 + subblock] =
                    (((pattern + subblock) & 15) | ((((pattern >> 4) + subblock) & 15) << 4)) as u8;
            }
        } else {
            assert_eq!(kind, 18);
            for field in 0..64 {
                block[2 + field] = (pattern + field * 17) as u8;
            }
            for subblock in 0..8 {
                let mut word = ((((pattern >> 7) + subblock) & 15) as u32) << 28;
                for group in 0..4 {
                    word |= (((pattern + group * 17 + subblock * 29) & 127) as u32) << (group * 7);
                }
                block[66 + subblock * 4..70 + subblock * 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        block
    }

    fn rust_iq2s_iq3xxs_into(kind: u32, source: &[u8], output: &mut [f32]) -> Result<(), String> {
        if kind == 22 {
            leleka_quant_core::iq2_s::decode_into(source, output)
        } else {
            assert_eq!(kind, 18);
            leleka_quant_core::iq3_xxs::decode_into(source, output)
        }
    }

    fn assert_iq2s_iq3xxs_c_bits(kind: u32, source: &[u8], finite: bool) {
        let bytes = if kind == 22 { 82 } else { 98 };
        let mut expected = vec![0.0; source.len() / bytes * 256];
        let mut actual = vec![0.0; expected.len()];
        decode_into(kind, source, &mut expected).unwrap();
        rust_iq2s_iq3xxs_into(kind, source, &mut actual).unwrap();
        for (position, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            if finite {
                assert!(actual.is_finite() && expected.is_finite());
            }
            if expected.is_nan() {
                assert!(actual.is_nan(), "kind {kind} position {position}");
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "kind {kind} position {position}"
                );
            }
        }
    }

    #[test]
    fn pinned_ggml_iq2s_iq3xxs_every_finite_fp16_matches_c_bits() {
        let mut headers = 0;
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 == 0x7c00 {
                continue;
            }
            for kind in [22, 18] {
                assert_iq2s_iq3xxs_c_bits(
                    kind,
                    &synthetic_iq2s_iq3xxs_block(kind, bits, usize::from(bits)),
                    true,
                );
            }
            headers += 1;
        }
        assert_eq!(headers, 63_488);
    }

    #[test]
    fn pinned_ggml_iq2s_iq3xxs_all_grid_sign_subscale_positions_match_c_bits() {
        let c_signs = pinned_c_table_bytes("ksigns_iq2xs", 128, 1);
        for kind in [22, 18] {
            let grid_count = if kind == 22 { 1024 } else { 256 };
            let group_count = if kind == 22 { 32 } else { 64 };
            let sign_count = if kind == 22 { 256 } else { 128 };
            let mut grids = vec![vec![false; grid_count]; group_count];
            let mut signs = vec![vec![false; sign_count]; 32];
            let mut scale = vec![[false; 16]; if kind == 22 { 16 } else { 8 }];
            let mut output_signs = vec![[false; 2]; 256];
            for pattern in 0..if kind == 22 { 1024 } else { 2048 } {
                let block = synthetic_iq2s_iq3xxs_block(kind, 0xb555, pattern);
                assert_iq2s_iq3xxs_c_bits(kind, &block, true);
                for group in 0..32 {
                    let sign = if kind == 22 {
                        let grid = usize::from(block[2 + group])
                            | (usize::from((block[66 + group / 4] >> ((group % 4) * 2)) & 3) << 8);
                        grids[group][grid] = true;
                        let sign = usize::from(block[34 + group]);
                        signs[group][sign] = true;
                        sign as u8
                    } else {
                        let subblock = group / 4;
                        let word = u32::from_le_bytes(
                            block[66 + subblock * 4..70 + subblock * 4]
                                .try_into()
                                .unwrap(),
                        );
                        let code = ((word >> ((group % 4) * 7)) & 127) as usize;
                        signs[group][code] = true;
                        grids[group * 2][usize::from(block[2 + group * 2])] = true;
                        grids[group * 2 + 1][usize::from(block[3 + group * 2])] = true;
                        c_signs[code]
                    };
                    for lane in 0..8 {
                        output_signs[group * 8 + lane][usize::from((sign >> lane) & 1)] = true;
                    }
                }
                for (position, seen) in scale.iter_mut().enumerate() {
                    let code = if kind == 22 {
                        (block[74 + position / 2] >> ((position % 2) * 4)) & 15
                    } else {
                        let word = u32::from_le_bytes(
                            block[66 + position * 4..70 + position * 4]
                                .try_into()
                                .unwrap(),
                        );
                        (word >> 28) as u8
                    };
                    seen[usize::from(code)] = true;
                }
            }
            assert!(grids.iter().all(|seen| seen.iter().all(|v| *v)));
            assert!(signs.iter().all(|seen| seen.iter().all(|v| *v)));
            assert!(scale.iter().all(|seen| seen.iter().all(|v| *v)));
            assert!(output_signs.iter().all(|seen| seen.iter().all(|v| *v)));
        }
    }

    #[test]
    fn pinned_ggml_iq2s_iq3xxs_every_raw_field_byte_matches_c_bits() {
        for kind in [22, 18] {
            let bytes = if kind == 22 { 82 } else { 98 };
            let mut seen = vec![[false; 256]; bytes - 2];
            for pattern in 0..=u8::MAX {
                let mut block = vec![0; bytes];
                block[..2].copy_from_slice(&0x3555u16.to_le_bytes());
                for (field, flags) in seen.iter_mut().enumerate() {
                    let value = pattern
                        .wrapping_mul((field * 2 + 1) as u8)
                        .rotate_left((field % 8) as u32)
                        .wrapping_add((field * 19) as u8);
                    block[2 + field] = value;
                    flags[usize::from(value)] = true;
                }
                assert_iq2s_iq3xxs_c_bits(kind, &block, true);
            }
            assert!(seen.iter().all(|seen| seen.iter().all(|v| *v)));
        }
    }

    #[test]
    fn pinned_ggml_iq2s_iq3xxs_all_nonfinite_headers_and_zero_fields_preserve_c_values() {
        let mut headers = 0;
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 != 0x7c00 {
                continue;
            }
            for kind in [22, 18] {
                let mut block = synthetic_iq2s_iq3xxs_block(kind, bits, usize::from(bits));
                assert_iq2s_iq3xxs_c_bits(kind, &block, false);
                block[2..].fill(0);
                assert_iq2s_iq3xxs_c_bits(kind, &block, false);
            }
            headers += 1;
        }
        assert_eq!(headers, 2048);
    }

    #[test]
    fn pinned_ggml_iq2s_iq3xxs_aligned_unaligned_bulk_and_shape_sentinels_match() {
        let edges = [
            0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555,
            0x3800, 0xb800, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
        ];
        for kind in [22, 18] {
            let bytes = if kind == 22 { 82 } else { 98 };
            for unaligned in [false, true] {
                let mut storage = vec![0; edges.len() * bytes + 16];
                let start = storage.as_ptr().align_offset(16) + usize::from(unaligned);
                let source = &mut storage[start..start + edges.len() * bytes];
                assert_eq!(
                    source.as_ptr().align_offset(16),
                    if unaligned { 15 } else { 0 }
                );
                for (number, bits) in edges.into_iter().enumerate() {
                    source[number * bytes..(number + 1) * bytes]
                        .copy_from_slice(&synthetic_iq2s_iq3xxs_block(kind, bits, number * 257));
                }
                assert_iq2s_iq3xxs_c_bits(kind, source, true);
                let outputs = edges.len() * 256;
                for (input_len, output_len) in [
                    (0, outputs),
                    (source.len() - 1, outputs),
                    (source.len(), outputs - 1),
                    (source.len(), outputs + 1),
                ] {
                    let mut output = vec![123.0; output_len];
                    assert!(
                        rust_iq2s_iq3xxs_into(kind, &source[..input_len], &mut output).is_err()
                    );
                    assert!(output.iter().all(|value| *value == 123.0));
                    assert!(decode_into(kind, &source[..input_len], &mut output).is_err());
                    assert!(output.iter().all(|value| *value == 123.0));
                }
            }
        }
    }
}
