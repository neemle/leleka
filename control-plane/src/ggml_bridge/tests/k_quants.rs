//! Q4_K and Q5_K bit parity with the pinned C reference.

use super::super::*;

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
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3800,
        0xb800, 0x3bff, 0xbbff, 0x3c00, 0xbc00, 0x3c01, 0xbc01, 0x7bff, 0xfbff,
    ];
    for kind in [12, 13] {
        for (left, d) in edges.into_iter().enumerate() {
            for (right, dmin) in edges.into_iter().enumerate() {
                let block = synthetic_k_block(kind, d, dmin, (left * 257 + right * 65_537) as u32);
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
                let block = synthetic_k_block(kind, d, dmin, (left * 257 + right * 65_537) as u32);
                assert_k_c_reference(kind, &block, false);
            }
        }
    }
}

#[test]
fn pinned_ggml_q4_q5_k_aligned_unaligned_bulk_and_shape_contracts_match_rust() {
    use leleka_quant_core::{q4_k, q5_k};
    let edges = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3800,
        0xb800, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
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
