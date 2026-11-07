//! Unit tests of this crate (moved out of `lib.rs` by STRA-338; the test ids are unchanged).

use super::*;

/// Pseudo-random Q8_0 blocks with varied scales.
fn random_q8_0_blocks() -> Vec<u8> {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut bytes = Vec::new();
    for b in 0..4096u32 {
        bytes.extend_from_slice(&f32_to_half_bits(0.001 * (1 + b % 7) as f32).to_le_bytes());
        bytes.extend((0..BLOCK).map(|_| ((next() % 255) as i32 - 127) as i8 as u8));
    }
    bytes
}

/// The dequantized values of Q8_0 blocks.
fn q8_0_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<Q8_0_BYTES>()
        .0
        .iter()
        .flat_map(|blk| {
            let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            blk[2..].iter().map(move |q| d * f32::from(*q as i8))
        })
        .collect()
}

#[test]
fn the_kar_probe_loses_less_with_more_levels_and_keeps_q8_0_layout() {
    let bytes = random_q8_0_blocks();
    let original = q8_0_values(&bytes);
    let error = |levels| {
        let out = kar_roundtrip_q8_0(&bytes, levels, "t").unwrap();
        assert_eq!(out.len(), bytes.len());
        let got = q8_0_values(&out);
        let num: f64 = original.iter().zip(&got).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        let den: f64 = original.iter().map(|a| f64::from(*a).powi(2)).sum();
        (num / den).sqrt()
    };
    let (e2, e4, e8) = (error(2), error(4), error(8));
    assert!(e2 > e4 && e4 > e8, "{e2} {e4} {e8}");
    assert!(e8 < 0.02, "{e8}");
}

#[test]
fn half_conversion_covers_normal_subnormal_and_special_values() {
    assert_eq!(half_to_f32(0x3C00), 1.0);
    assert_eq!(half_to_f32(0xC000), -2.0);
    assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(half_to_f32(0x7BFF), 65504.0);
    assert_eq!(half_to_f32(0x0000), 0.0);
    assert!(half_to_f32(0x7C00).is_infinite());
    assert!(half_to_f32(0x7E00).is_nan());
}

#[test]
fn sliding_layers_are_the_even_ones() {
    let c = Config {
        blocks: 4,
        n_embd: 64,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 16,
        n_expert: 4,
        n_expert_used: 2,
        n_ff: 64,
        sliding_window: 4,
        rms_eps: 1e-5,
        yarn: ops::Yarn::gpt_oss(10000.0, 32.0, 4096),
        vocab: 96,
        context_length: 4096,
    };
    assert!(c.is_sliding(0) && !c.is_sliding(1) && c.is_sliding(2));
}
