//! The hyper-connection matrices that the Qwen4 file keeps in Q8_0, as the BF16 words the window kernels read.
//!
//! The rule, recorded so a later comparison against a reference can tell whether it matters: every Q8_0 block is
//! decoded to F32 as `d * q` (`d` the block's F16 scale, `q` the signed byte; the product has at most 18 significant
//! bits, so the F32 value is exact), and that value is rounded once to BF16 with round-to-nearest, ties to even.
//! BF16 is the widest element type the window's hyper-connection kernels and planners take. Only the converted words
//! are kept; the Q8_0 bytes of a row are dropped as soon as the row is converted.

use super::super::decode;
use super::{InputBindingError, InputResult};

/// `value` rounded to the nearest BF16 word, ties to even; a finite value never rounds to a non-finite word.
pub(super) fn round_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let lowest_kept = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lowest_kept);
    (rounded >> 16) as u16
}

/// Append the BF16 words of one Q8_0 row.
pub(super) fn push_dequantised_row(values: &mut Vec<u16>, row: &[u8]) -> InputResult<()> {
    let columns = row.len() / 34 * 32;
    let decoded = decode::row(8, row, columns)?;
    for value in decoded.iter() {
        let word = round_to_bf16(*value);
        if !f32::from_bits(u32::from(word) << 16).is_finite() {
            return Err(InputBindingError::NonFinite);
        }
        values.push(word);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scale word of F16 0.1 (nearest).
    const SCALE_BITS: u16 = 0x2e66;

    fn block(scale_bits: u16, quants: [i8; 32]) -> Vec<u8> {
        let mut bytes = scale_bits.to_le_bytes().to_vec();
        bytes.extend(quants.iter().map(|q| *q as u8));
        bytes
    }

    #[test]
    fn rounding_is_to_nearest_with_ties_to_even() {
        assert_eq!(round_to_bf16(1.0), 0x3f80);
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80, "a tie below an even word stays");
        assert_eq!(round_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82, "a tie below an odd word moves up");
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(round_to_bf16(-f32::from_bits(0x3f80_7fff)), 0xbf80);
    }

    #[test]
    fn a_q8_0_row_is_the_scaled_bytes_rounded_once() {
        let mut quants = [0i8; 32];
        for (i, q) in quants.iter_mut().enumerate() {
            *q = (i as i8 - 16) * 7 % 127;
        }
        let row = block(SCALE_BITS, quants);
        let mut words = Vec::new();
        push_dequantised_row(&mut words, &row).unwrap();
        let scale = leleka_quant_core::f16_bits_to_f32(SCALE_BITS);
        for (word, q) in words.iter().zip(quants) {
            assert_eq!(*word, round_to_bf16(scale * f32::from(q)));
        }
        assert_eq!(words.len(), 32);
    }
}
