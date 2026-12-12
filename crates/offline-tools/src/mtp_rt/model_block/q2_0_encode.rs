//! Q2_0 encoder for the routed draft experts: 64-value blocks, an fp16 scale and codes `q + 1` for `q` in -1..=2.
//! Per block the scale is the one of 17 candidates between half the largest magnitude and the whole of it with the
//! smallest squared error; the codes are then taken against the stored fp16 value.

use leleka_quant_core::f16_bits_to_f32;

use crate::{Result, half::f32_to_f16_bits};

const VALUES: usize = 64;
const CANDIDATES: u8 = 17;

pub(super) fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let (blocks, rest) = values.as_chunks::<VALUES>();
    if !rest.is_empty() {
        return Err("Q2_0: not a whole number of 64-value blocks".into());
    }
    let mut out = Vec::with_capacity(blocks.len() * 18);
    for block in blocks {
        encode_block(&mut out, block);
    }
    Ok(out)
}

fn quantize(value: f32, scale: f32) -> f32 {
    if scale > 0.0 { (value / scale).round_ties_even().clamp(-1.0, 2.0) } else { 0.0 }
}

fn error_at(block: &[f32; VALUES], scale: f32) -> f64 {
    block.iter().map(|v| f64::from(quantize(*v, scale) * scale - v).powi(2)).sum()
}

/// The candidate scale with the smallest squared error; the first one wins a tie.
fn best_scale(block: &[f32; VALUES]) -> f32 {
    let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut best = (f64::INFINITY, amax);
    for step in 0..CANDIDATES {
        let scale = amax * (0.5 + 0.5 * f32::from(step) / f32::from(CANDIDATES - 1));
        let error = error_at(block, scale);
        if error < best.0 {
            best = (error, scale);
        }
    }
    best.1
}

fn encode_block(out: &mut Vec<u8>, block: &[f32; VALUES]) {
    let bits = f32_to_f16_bits(best_scale(block));
    let scale = f16_bits_to_f32(bits);
    out.extend_from_slice(&bits.to_le_bytes());
    for four in block.as_chunks::<4>().0 {
        let code = |v: f32| (quantize(v, scale) + 1.0) as u8;
        out.push(four.iter().enumerate().fold(0u8, |byte, (i, v)| byte | (code(*v) << (2 * i))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_four_levels_survive_a_round_trip_through_the_decoder() {
        let mut block = [0.0f32; VALUES];
        for (i, v) in block.iter_mut().enumerate() {
            *v = [-0.5, 0.0, 0.5, 1.0][i % 4];
        }
        let bytes = encode(&block).unwrap();
        let mut back = [0.0f32; VALUES];
        leleka_quant_core::q2_0::decode_into(&bytes, &mut back).unwrap();
        assert_eq!(back, block);
    }

    #[test]
    fn a_zero_block_stays_zero_and_a_partial_block_is_refused() {
        let bytes = encode(&[0.0f32; VALUES]).unwrap();
        assert_eq!(&bytes[..2], &[0, 0]);
        assert!(bytes[2..].iter().all(|b| *b == 0b0101_0101));
        assert!(encode(&[0.0f32; 63]).is_err());
    }
}
