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
}
