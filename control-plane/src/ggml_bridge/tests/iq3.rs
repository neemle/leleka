//! The pinned C reference against the Rust IQ3 decoder and the block geometry.

use super::super::*;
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

/// Which values each packed field of an IQ3_S block has taken over the sweep.
struct Iq3Coverage {
    low_fields: [[bool; 256]; 64],
    high_fields: [[bool; 256]; 8],
    sign_fields: [[bool; 256]; 32],
    scale_nibbles: [[bool; 16]; 8],
    grid_indexes: [bool; 512],
}

impl Iq3Coverage {
    fn new() -> Self {
        Self {
            low_fields: [[false; 256]; 64],
            high_fields: [[false; 256]; 8],
            sign_fields: [[false; 256]; 32],
            scale_nibbles: [[false; 16]; 8],
            grid_indexes: [false; 512],
        }
    }

    fn record(&mut self, block: &[u8; iq3_s::BLOCK_BYTES]) {
        for (field, value) in block[2..66].iter().enumerate() {
            self.low_fields[field][usize::from(*value)] = true;
        }
        for (field, value) in block[66..74].iter().enumerate() {
            self.high_fields[field][usize::from(*value)] = true;
        }
        for (field, value) in block[74..106].iter().enumerate() {
            self.sign_fields[field][usize::from(*value)] = true;
        }
        for subblock in 0..8 {
            let nibble = (block[106 + subblock / 2] >> (4 * (subblock % 2))) & 15;
            self.scale_nibbles[subblock][usize::from(nibble)] = true;
            for part in 0..8 {
                let grid = usize::from(block[2 + 8 * subblock + part])
                    | (usize::from((block[66 + subblock] >> part) & 1) << 8);
                self.grid_indexes[grid] = true;
            }
        }
    }

    fn assert_complete(&self) {
        assert!(self.low_fields.iter().flatten().all(|seen| *seen));
        assert!(self.high_fields.iter().flatten().all(|seen| *seen));
        assert!(self.sign_fields.iter().flatten().all(|seen| *seen));
        assert!(self.scale_nibbles.iter().flatten().all(|seen| *seen));
        assert!(self.grid_indexes.iter().all(|seen| *seen));
    }
}

#[test]
fn pinned_ggml_iq3_matches_rust_bits_for_every_finite_fp16_scale() {
    // Exhaust all 63,488 finite binary16 encodings, including both signed
    // zeros, every subnormal/normal and both signs of the maximum finite.
    let mut coverage = Iq3Coverage::new();
    let mut compared = 0;
    for scale_bits in 0..=u16::MAX {
        if scale_bits & 0x7c00 == 0x7c00 {
            continue;
        }
        let block = synthetic_iq3_block(scale_bits, u32::from(scale_bits));
        assert_exact_iq3_bits(&block, u32::from(scale_bits));
        coverage.record(&block);
        compared += 1;
    }
    assert_eq!(compared, 63_488);
    coverage.assert_complete();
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
