//! Q8_0 and IQ4_XS bit parity with the pinned C reference.

use super::super::*;
use super::common::with_source;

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

/// C and Rust agree bit for bit on the corpus of `scale`; records the codes the blocks used per position.
fn assert_q8_finite_bits(scale: u16, position_codes: &mut [[bool; 256]; 32]) {
    use leleka_quant_core::q8_0;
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
}

#[test]
fn pinned_ggml_q8_matches_rust_bits_for_every_finite_scale_and_signed_codepoint() {
    let mut position_codes = [[false; 256]; 32];
    let mut compared = 0;
    for scale in 0..=u16::MAX {
        if scale & 0x7c00 == 0x7c00 {
            continue;
        }
        assert_q8_finite_bits(scale, &mut position_codes);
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

/// Which subscales, packed bytes and codepoints the IQ4_XS sweep has produced.
struct Iq4xsCoverage {
    subscales: [[bool; 64]; 8],
    packed_fields: [[bool; 256]; 128],
    codepoints: [[bool; 16]; 256],
}

impl Iq4xsCoverage {
    /// Records one 16-byte subblock and returns its six-bit subscale.
    fn record_subblock(&mut self, block: &[u8; 136], subblock: usize) -> usize {
        let high = u16::from_le_bytes([block[2], block[3]]);
        let six = usize::from((block[4 + subblock / 2] >> (4 * (subblock % 2))) & 15)
            | (usize::from((high >> (2 * subblock)) & 3) << 4);
        self.subscales[subblock][six] = true;
        let mut low_seen = [false; 16];
        let mut high_seen = [false; 16];
        for position in 0..16 {
            let field = subblock * 16 + position;
            let packed = block[8 + field];
            self.packed_fields[field][usize::from(packed)] = true;
            self.codepoints[subblock * 32 + position][usize::from(packed & 15)] = true;
            self.codepoints[subblock * 32 + position + 16][usize::from(packed >> 4)] = true;
            low_seen[usize::from(packed & 15)] = true;
            high_seen[usize::from(packed >> 4)] = true;
        }
        assert!(low_seen.into_iter().all(|seen| seen));
        assert!(high_seen.into_iter().all(|seen| seen));
        six
    }

    /// Records a block and returns the subscales it holds.
    fn record(&mut self, block: &[u8; 136], scale_subscales: &mut [bool; 64]) {
        for subblock in 0..8 {
            scale_subscales[self.record_subblock(block, subblock)] = true;
        }
    }
}

/// C and Rust agree bit for bit on a block with a finite scale.
fn assert_iq4xs_finite_bits(block: &[u8; 136], scale: u16, group: usize) {
    use leleka_quant_core::iq4_xs;
    let mut reference = [0.0; iq4_xs::BLOCK_ELEMENTS];
    decode_into(23, block, &mut reference).unwrap();
    let actual = iq4_xs::decode_block(block).unwrap();
    for (element, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
        assert!(actual.is_finite() && reference.is_finite());
        assert_eq!(
            actual.to_bits(),
            reference.to_bits(),
            "IQ4_XS scale={scale:#06x} group={group} element={element}"
        );
    }
}

#[test]
fn pinned_ggml_iq4xs_matches_rust_bits_for_every_finite_scale_subscale_and_codepoint() {
    let mut coverage = Iq4xsCoverage {
        subscales: [[false; 64]; 8],
        packed_fields: [[false; 256]; 128],
        codepoints: [[false; 16]; 256],
    };
    let mut compared = 0;
    for scale in 0..=u16::MAX {
        if scale & 0x7c00 == 0x7c00 {
            continue;
        }
        let mut scale_subscales = [false; 64];
        for group in 0..8 {
            let block = iq4xs_corpus(scale, group);
            coverage.record(&block, &mut scale_subscales);
            assert_iq4xs_finite_bits(&block, scale, group);
        }
        assert!(scale_subscales.into_iter().all(|seen| seen));
        compared += 1;
    }
    assert_eq!(compared, 63_488);
    assert!(coverage.subscales.iter().flatten().all(|seen| *seen));
    assert!(coverage.packed_fields.iter().flatten().all(|seen| *seen));
    assert!(coverage.codepoints.iter().flatten().all(|seen| *seen));
}

/// Notes which subblocks of `block` carry the zero subscale (six-bit code 32).
fn note_zero_subscales(block: &[u8; 136], zero_positions: &mut [bool; 8]) {
    let high = u16::from_le_bytes([block[2], block[3]]);
    for (subblock, zero) in zero_positions.iter_mut().enumerate() {
        let six = ((block[4 + subblock / 2] >> (4 * (subblock % 2))) & 15)
            | (((high >> (2 * subblock)) & 3) as u8) << 4;
        *zero |= six == 32;
    }
}

/// Compares one non-finite-scale block in C and Rust and returns the number of NaN outputs.
fn count_iq4xs_nonfinite_nans(block: &[u8; 136]) -> usize {
    use leleka_quant_core::iq4_xs;
    let mut reference = [0.0; iq4_xs::BLOCK_ELEMENTS];
    let mut actual = [0.0; iq4_xs::BLOCK_ELEMENTS];
    decode_into(23, block, &mut reference).unwrap();
    iq4_xs::decode_into(block, &mut actual).unwrap();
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
    nan_count
}

#[test]
fn pinned_ggml_iq4xs_nonfinite_and_zero_subscale_match_rust_classification_and_inf_signs() {
    let mut zero_positions = [false; 8];
    let mut compared = 0;
    for scale in 0..=u16::MAX {
        if scale & 0x7c00 != 0x7c00 {
            continue;
        }
        let mut nan_count = 0;
        for group in 0..8 {
            let block = iq4xs_corpus(scale, group);
            nan_count += count_iq4xs_nonfinite_nans(&block);
            note_zero_subscales(&block, &mut zero_positions);
        }
        assert_eq!(nan_count, if scale & 0x03ff == 0 { 32 } else { 2048 });
        compared += 1;
    }
    assert_eq!(compared, 2_048);
    assert!(zero_positions.into_iter().all(|seen| seen));
}

/// Fills `source` with one edge-scale block per entry of `scales` for `kind` (Q8_0 or IQ4_XS).
fn fill_batch(kind: u32, source: &mut [u8], scales: &[u16], block_bytes: usize) {
    for (number, scale) in scales.iter().enumerate() {
        let destination = &mut source[number * block_bytes..(number + 1) * block_bytes];
        if kind == 8 {
            destination.copy_from_slice(&q8_corpus(*scale)[..34]);
        } else {
            destination.copy_from_slice(&iq4xs_corpus(*scale, number % 8));
        }
    }
}

/// The batch decodes bit for bit like the C bridge from an unaligned source.
fn check_unaligned_batch(kind: u32, source: &mut [u8], scales: &[u16], elements: usize) {
    use leleka_quant_core::{iq4_xs, q8_0};
    fill_batch(kind, source, scales, source.len() / scales.len());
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

#[test]
fn pinned_ggml_q8_and_iq4xs_unaligned_batches_match_rust_bits() {
    use leleka_quant_core::{iq4_xs, q8_0};
    for (kind, block_bytes, elements) in [
        (8, q8_0::BLOCK_BYTES, q8_0::BLOCK_ELEMENTS),
        (23, iq4_xs::BLOCK_BYTES, iq4_xs::BLOCK_ELEMENTS),
    ] {
        let scales = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3c00,
            0xbc00, 0x7bff, 0xfbff,
        ];
        with_source(scales.len() * block_bytes, true, |source| {
            check_unaligned_batch(kind, source, &scales, elements)
        });
    }
}
