//! The pinned C reference against the Rust IQ4 decoder.

use super::super::*;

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

/// Which packed bytes and 4-bit codepoints each position has taken over the sweep.
struct Iq4Coverage {
    packed_fields: [[bool; 256]; 16],
    codepoints: [[bool; 16]; 32],
}

impl Iq4Coverage {
    fn record(&mut self, block: &[u8; 18]) {
        let mut low_seen = [false; 16];
        let mut high_seen = [false; 16];
        for (field, byte) in block[2..].iter().enumerate() {
            self.packed_fields[field][usize::from(*byte)] = true;
            self.codepoints[field][usize::from(byte & 15)] = true;
            self.codepoints[field + 16][usize::from(byte >> 4)] = true;
            low_seen[usize::from(byte & 15)] = true;
            high_seen[usize::from(byte >> 4)] = true;
        }
        assert!(low_seen.into_iter().all(|seen| seen));
        assert!(high_seen.into_iter().all(|seen| seen));
    }
}

/// The C reference and the Rust decoder agree bit for bit on a block with a finite scale.
fn assert_iq4_finite_bits(block: &[u8; 18], scale_bits: u16) {
    use leleka_quant_core::iq4_nl;
    let mut reference = [0.0; iq4_nl::BLOCK_ELEMENTS];
    decode_into(20, block, &mut reference).unwrap();
    let actual = iq4_nl::decode_block(block).unwrap();
    for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
        assert!(actual.is_finite() && reference.is_finite());
        assert_eq!(
            actual.to_bits(),
            reference.to_bits(),
            "IQ4_NL scale={scale_bits:#06x} element={element} block={block:?}"
        );
    }
}

#[test]
fn pinned_ggml_iq4_matches_rust_bits_for_every_finite_fp16_scale() {
    let mut coverage = Iq4Coverage {
        packed_fields: [[false; 256]; 16],
        codepoints: [[false; 16]; 32],
    };
    let mut compared = 0;
    for scale_bits in 0..=u16::MAX {
        if scale_bits & 0x7c00 == 0x7c00 {
            continue;
        }
        let block = synthetic_iq4_block(scale_bits, u32::from(scale_bits));
        assert_iq4_finite_bits(&block, scale_bits);
        coverage.record(&block);
        compared += 1;
    }
    assert_eq!(compared, 63_488);
    assert!(coverage.packed_fields.iter().flatten().all(|seen| *seen));
    assert!(coverage.codepoints.iter().flatten().all(|seen| *seen));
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

/// Infinite scales give identical infinities; other non-finite scales give NaN in all three decoders.
fn assert_iq4_nonfinite_block(scale_bits: u16) {
    use leleka_quant_core::iq4_nl;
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
}

#[test]
fn pinned_ggml_iq4_nonfinite_classification_matches_rust_without_refusal() {
    let mut compared = 0;
    for scale_bits in 0..=u16::MAX {
        if scale_bits & 0x7c00 != 0x7c00 {
            continue;
        }
        assert_iq4_nonfinite_block(scale_bits);
        compared += 1;
    }
    assert_eq!(compared, 2_048);
}
