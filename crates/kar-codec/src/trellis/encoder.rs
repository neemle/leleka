//! The CPU encoder of one block. It is the definition the GPU encoder is checked against: the same arithmetic in the
//! same order gives the same bytes.

use super::value_table::state_values;
use super::viterbi::{Workspace, search_tail_biting};
use super::{BRANCHES, SYMBOL_BITS};
use crate::expert_file::BLOCK_WEIGHTS;
use crate::{f16_bits_to_f32, f32_to_f16_bits};

/// Encodes made after the first one, each at the least-squares scale of the path before it.
const REFITS: usize = 1;

/// The best encoding of a block found so far.
struct Best {
    error: f64,
    scale: u16,
    path: [u16; BLOCK_WEIGHTS],
}

/// One thread's encoder.
pub struct BlockEncoder {
    /// The int8 value of every state, as f32.
    pub(super) values: Vec<f32>,
    pub(super) root_mean_square: f32,
    pub(super) workspace: Workspace,
}

impl Default for BlockEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockEncoder {
    pub fn new() -> Self {
        let values: Vec<f32> = state_values().into_iter().map(f32::from).collect();
        let root_mean_square = root_mean_square(&values);
        Self { values, root_mean_square, workspace: Workspace::new() }
    }

    /// The root mean square of the code's values: the scale of a block starts at the ratio of the two.
    pub fn code_root_mean_square(&self) -> f32 {
        self.root_mean_square
    }

    /// Writes the 96 code bytes of `BLOCK_WEIGHTS` finite weights and returns the f16 scale bits.
    pub fn encode(&mut self, weights: &[f32], codes: &mut [u8]) -> u16 {
        self.encode_weighted(weights, &[1.0; BLOCK_WEIGHTS], codes)
    }

    /// As `encode`, minimising the squared error of every weight times its finite, non-negative importance.
    pub fn encode_weighted(&mut self, weights: &[f32], importance: &[f32], codes: &mut [u8]) -> u16 {
        assert_eq!((weights.len(), importance.len()), (BLOCK_WEIGHTS, BLOCK_WEIGHTS), "a whole block");
        let block = (weights, importance);
        let mut best = Best { error: f64::INFINITY, scale: 0, path: [0; BLOCK_WEIGHTS] };
        let mut scale = stored_form(root_mean_square(weights) / self.root_mean_square);
        for _ in 0..=REFITS {
            if scale <= 0.0 {
                break;
            }
            let fitted = self.encode_at(block, scale, &mut best);
            if fitted == scale {
                break;
            }
            scale = fitted;
        }
        // A block of zeros, or one too small for any f16 scale.
        if best.error.is_infinite() {
            self.offer(block, 0.0, &[0; BLOCK_WEIGHTS], &mut best);
        }
        pack(&best.path, codes);
        best.scale
    }

    /// Searches at `scale`, offers the path there and at its least-squares scale, and returns that scale as stored.
    ///
    /// The trellis runs from the last weight to the first, so that the state of weight `t` is the window of the bit
    /// stream that starts at its own symbol.
    fn encode_at(&mut self, block: (&[f32], &[f32]), scale: f32, best: &mut Best) -> f32 {
        let (weights, importance) = block;
        let targets: [f32; BLOCK_WEIGHTS] = std::array::from_fn(|step| weights[BLOCK_WEIGHTS - 1 - step] / scale);
        let reversed: [f32; BLOCK_WEIGHTS] = std::array::from_fn(|step| importance[BLOCK_WEIGHTS - 1 - step]);
        let mut path = [0u16; BLOCK_WEIGHTS];
        search_tail_biting(&self.values, (&targets, &reversed), &mut self.workspace, &mut path);
        self.offer(block, scale, &path, best);
        let fitted = self.least_squares_scale(block, &path);
        self.offer(block, fitted, &path, best);
        stored_form(fitted)
    }

    fn least_squares_scale(&self, (weights, importance): (&[f32], &[f32]), path: &[u16; BLOCK_WEIGHTS]) -> f32 {
        let (mut cross, mut power) = (0.0f64, 0.0f64);
        for (step, &state) in path.iter().enumerate() {
            let value = f64::from(self.values[usize::from(state)]);
            let weighted = f64::from(importance[BLOCK_WEIGHTS - 1 - step]) * value;
            cross += f64::from(weights[BLOCK_WEIGHTS - 1 - step]) * weighted;
            power += value * weighted;
        }
        if power > 0.0 { (cross / power).max(0.0) as f32 } else { 0.0 }
    }

    /// Keeps `path` at `scale` (as stored in f16) if it is the closest encoding so far.
    fn offer(
        &self,
        (weights, importance): (&[f32], &[f32]),
        scale: f32,
        path: &[u16; BLOCK_WEIGHTS],
        best: &mut Best,
    ) {
        let stored = f32_to_f16_bits(scale);
        let scale = f16_bits_to_f32(stored);
        let error: f64 = path
            .iter()
            .enumerate()
            .map(|(step, &state)| {
                let value = self.values[usize::from(state)] * scale;
                let at = BLOCK_WEIGHTS - 1 - step;
                f64::from(importance[at]) * f64::from(weights[at] - value).powi(2)
            })
            .sum();
        if error < best.error {
            *best = Best { error, scale: stored, path: *path };
        }
    }
}

/// A scale as the file holds it.
pub(super) fn stored_form(scale: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(scale))
}

pub(super) fn root_mean_square(values: &[f32]) -> f32 {
    (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32).sqrt()
}

/// The symbols of the path, weight 0 first, as a little-endian bit stream.
pub(super) fn pack(path: &[u16; BLOCK_WEIGHTS], codes: &mut [u8]) {
    codes.fill(0);
    let width = SYMBOL_BITS as usize;
    for t in 0..BLOCK_WEIGHTS {
        let symbol = usize::from(path[BLOCK_WEIGHTS - 1 - t]) % BRANCHES;
        for bit in 0..width {
            let at = t * width + bit;
            codes[at / 8] |= (((symbol >> bit) & 1) as u8) << (at % 8);
        }
    }
}
