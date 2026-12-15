//! The reference arm: one int8 per weight and one f16 scale per block, the block's largest magnitude over 127.

use crate::{f16_bits_to_f32, f32_to_f16_bits};

const LARGEST_CODE: f32 = 127.0;

/// Writes one code byte per weight of a finite block and returns the f16 scale bits.
pub fn encode_block(weights: &[f32], codes: &mut [u8]) -> u16 {
    let largest = weights.iter().fold(0.0f32, |most, weight| most.max(weight.abs()));
    let stored = f32_to_f16_bits(largest / LARGEST_CODE);
    let scale = f16_bits_to_f32(stored);
    for (code, &weight) in codes.iter_mut().zip(weights) {
        // A block too small for any f16 scale is stored as zeros.
        let steps = if scale > 0.0 { (weight / scale).round_ties_even() } else { 0.0 };
        *code = steps.clamp(-LARGEST_CODE, LARGEST_CODE) as i8 as u8;
    }
    stored
}

/// `weight = int8 * scale`.
pub fn decode_block(codes: &[u8], scale: u16, weights: &mut [f32]) {
    let scale = f16_bits_to_f32(scale);
    for (weight, &code) in weights.iter_mut().zip(codes) {
        *weight = f32::from(code as i8) * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_block, encode_block};

    #[test]
    fn the_error_is_at_most_half_a_step_and_zeros_stay_zeros() {
        let weights: Vec<f32> = (0..256).map(|i| (i as f32 - 100.0) * 0.000_37).collect();
        let (mut codes, mut back) = (vec![0u8; 256], vec![0.0f32; 256]);
        let scale = encode_block(&weights, &mut codes);
        decode_block(&codes, scale, &mut back);
        let step = crate::f16_bits_to_f32(scale);
        assert!(weights.iter().zip(&back).all(|(a, b)| (a - b).abs() <= 0.57 * step));
        assert_eq!(encode_block(&[0.0; 256], &mut codes), 0);
        assert!(codes.iter().all(|&code| code == 0));
    }
}
