//! The decoder of one block: stored bytes only, nothing shared with the search.

use super::{BLOCK_CODE_BYTES, STATES, SYMBOL_BITS};
use crate::f16_bits_to_f32;

/// The state of weight `t`: the 12 bits of the block's code from bit `3 t` on, wrapping at the end of the block.
pub fn state_of(codes: &[u8], t: usize) -> usize {
    let first = t * SYMBOL_BITS as usize;
    let window = (0..3).fold(0u32, |word, n| word | u32::from(codes[(first / 8 + n) % BLOCK_CODE_BYTES]) << (8 * n));
    (window >> (first % 8)) as usize % STATES
}

/// `weight = values[state] * scale`, `values` being `value_table::state_values`.
pub fn decode_block(values: &[i8], codes: &[u8], scale: u16, weights: &mut [f32]) {
    let scale = f16_bits_to_f32(scale);
    for (t, weight) in weights.iter_mut().enumerate() {
        *weight = f32::from(values[state_of(codes, t)]) * scale;
    }
}
