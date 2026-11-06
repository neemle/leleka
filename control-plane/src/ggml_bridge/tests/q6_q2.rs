//! Q6_K and Q2_K bit parity with the pinned C reference.

use super::super::*;
use super::common::{assert_shape_refusals, with_source};

// The field generator does not call either Rust decoder or its unpack helper.
fn synthetic_q6_q2_block(kind: u32, bits: u16, pattern: u32) -> Vec<u8> {
    if kind == 42 {
        synthetic_q2_block(bits, pattern)
    } else {
        assert_eq!(kind, 14);
        synthetic_q6_block(bits, pattern)
    }
}

/// A Q2_K block (18 bytes): the scale bits, then four 2-bit fields per byte.
fn synthetic_q2_block(bits: u16, pattern: u32) -> Vec<u8> {
    let mut block = vec![0u8; 18];
    block[..2].copy_from_slice(&bits.to_le_bytes());
    for (lane, byte) in block[2..].iter_mut().enumerate() {
        for field in 0..4 {
            *byte |= (((pattern as usize + lane + field) & 3) as u8) << (field * 2);
        }
    }
    block
}

/// A Q6_K block (210 bytes): low and high code planes, 16 scales and the scale bits.
fn synthetic_q6_block(bits: u16, pattern: u32) -> Vec<u8> {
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
            let code = ((low >> ((quadrant / 2) * 4)) & 15) | (((high >> (quadrant * 2)) & 3) << 4);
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

/// A block whose raw fields (from `start`) are a pattern-dependent permutation of all byte values.
fn raw_field_block(kind: u32, bytes: usize, pattern: u8) -> Vec<u8> {
    let fields = if kind == 14 { 208 } else { 16 };
    let start = if kind == 14 { 0 } else { 2 };
    let mut block = vec![0u8; bytes];
    let header = if kind == 14 { 208 } else { 0 };
    block[header..header + 2].copy_from_slice(&0x3555u16.to_le_bytes());
    for field in 0..fields {
        block[start + field] = pattern
            .wrapping_mul((field * 2 + 1) as u8)
            .rotate_left((field % 8) as u32)
            .wrapping_add((field * 19) as u8);
    }
    block
}

/// Notes the 2-bit code of every one of the 64 positions of a Q2_K block.
fn note_q2_codes(codes_seen: &mut [[bool; 4]], block: &[u8]) {
    for (position, seen) in codes_seen.iter_mut().enumerate() {
        let code = (block[2 + position / 4] >> ((position % 4) * 2)) & 3;
        seen[usize::from(code)] = true;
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
            let block = raw_field_block(kind, bytes as usize, pattern);
            for (field, seen) in raw_seen.iter_mut().enumerate() {
                seen[usize::from(block[start + field])] = true;
            }
            if kind == 42 {
                note_q2_codes(&mut codes_seen, &block);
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

/// Decodes `edges.len()` blocks of edge scales in `source` and checks the shape refusals.
fn check_q6_q2_bulk(kind: u32, edges: &[u16], source: &mut [u8]) {
    let (elements, bytes) = gguf::block_geometry(kind).unwrap();
    let bytes = bytes as usize;
    for (number, bits) in edges.iter().enumerate() {
        let block = synthetic_q6_q2_block(kind, *bits, number as u32 * 257);
        source[number * bytes..(number + 1) * bytes].copy_from_slice(&block);
    }
    assert_q6_q2_c_bits(kind, source, true);
    let outputs = edges.len() * elements as usize;
    let cases = [
        (0, outputs),
        (source.len() - 1, outputs),
        (source.len(), outputs - 1),
        (source.len(), outputs + 1),
    ];
    assert_shape_refusals(kind, source, &cases, |input, output| {
        rust_q6_q2_into(kind, input, output)
    });
}

#[test]
fn pinned_ggml_q6_q2_aligned_unaligned_bulk_and_shape_sentinels_match() {
    let edges = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3800,
        0xb800, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
    ];
    for kind in [14, 42] {
        let bytes = gguf::block_geometry(kind).unwrap().1 as usize;
        for unaligned in [false, true] {
            with_source(edges.len() * bytes, unaligned, |source| {
                check_q6_q2_bulk(kind, &edges, source)
            });
        }
    }
}
