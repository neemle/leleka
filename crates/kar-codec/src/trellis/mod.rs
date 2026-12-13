//! Fixed-rate trellis coded quantization over a tail-biting bitshift trellis, after QTIP (arXiv 2406.11235), written
//! from the paper's description only.
//!
//! A block of 256 weights is one f16 scale and 3 bits per weight. The value of weight `t` is `scale * value_of(state)`,
//! where the state is the `STATE_BITS` of the block's little-endian bit stream that start at bit `SYMBOL_BITS * t`,
//! wrapping at the end of the block. So one weight needs only its own window of bits and the block's scale.

pub mod decoder;
pub mod encoder;
pub mod shaped;
pub mod value_table;
mod viterbi;

#[cfg(test)]
mod tests;

/// Bits of a trellis state.
pub const STATE_BITS: u32 = 12;
/// Stored bits per weight.
pub const SYMBOL_BITS: u32 = 3;
/// Code bytes of one block.
pub const BLOCK_CODE_BYTES: usize = crate::expert_file::BLOCK_WEIGHTS * SYMBOL_BITS as usize / 8;
/// The name of this code, written beside the data it made.
pub const CODE_NAME: &str = "trellis-l12-k3-golden-gaussian-int8";

const STATES: usize = 1 << STATE_BITS;
/// Successors of a state.
const BRANCHES: usize = 1 << SYMBOL_BITS;
/// States that share their successors: all but their oldest symbol.
const NODES: usize = STATES / BRANCHES;
