//! Noise shaping: the codes of a block when its error `e` counts `|e|^2 + sum_r (v_r . e)^2` for a few directions
//! `v_r`. The CPU definition of the GPU kernel: the same arithmetic in the same order gives the same bytes.
//!
//! A target shifted by `sum_r a_r v_r` makes the plain search minimise `|e|^2 + 2 sum_r a_r (v_r . e)`; `a_r` is
//! stepped towards `v_r . e` over several searches and the path of the smallest true cost is kept.

use super::encoder::{BlockEncoder, pack, root_mean_square, stored_form};
use super::viterbi::search_tail_biting;
use crate::expert_file::BLOCK_WEIGHTS;
use crate::{f16_bits_to_f32, f32_to_f16_bits};

/// The most directions a block can shape its error by.
pub const MAX_RANK: usize = 16;

/// The sum in the order the GPU adds: pairwise within 32 terms, then the sums one after another.
fn tree_sum(term: impl Fn(usize) -> f64) -> f64 {
    let mut total = 0.0;
    for first in (0..BLOCK_WEIGHTS).step_by(32) {
        let mut lanes: [f64; 32] = std::array::from_fn(|lane| term(first + lane));
        for offset in [16, 8, 4, 2, 1] {
            for lane in 0..offset {
                lanes[lane] += lanes[lane + offset];
            }
        }
        total += lanes[0];
    }
    total
}

/// The sums a path's cost is made of.
struct Sums {
    cross: f64,
    power: f64,
    energy: f64,
    dot_weights: Vec<f64>,
    dot_path: Vec<f64>,
}

impl Sums {
    fn cost(&self, scale: f64) -> f64 {
        let mut cost = self.energy;
        cost -= 2.0 * scale * self.cross;
        cost += scale * scale * self.power;
        for (&weights, &path) in self.dot_weights.iter().zip(&self.dot_path) {
            let along = weights - scale * path;
            cost += along * along;
        }
        cost
    }

    /// The least-squares scale of the plain squared error.
    fn plain_scale(&self) -> f32 {
        if self.power > 0.0 { (self.cross / self.power).max(0.0) as f32 } else { 0.0 }
    }

    /// The least-squares scale of the shaped cost.
    fn least_squares_scale(&self) -> f32 {
        let (mut cross, mut power) = (self.cross, self.power);
        for (&weights, &path) in self.dot_weights.iter().zip(&self.dot_path) {
            cross += weights * path;
            power += path * path;
        }
        if power > 0.0 { (cross / power).max(0.0) as f32 } else { 0.0 }
    }
}

struct Best {
    cost: f64,
    scale: u16,
    path: [u16; BLOCK_WEIGHTS],
}

impl Best {
    fn offer(&mut self, sums: &Sums, scale: f32, path: &[u16; BLOCK_WEIGHTS]) {
        let stored = f32_to_f16_bits(scale);
        let cost = sums.cost(f64::from(f16_bits_to_f32(stored)));
        if cost < self.cost {
            *self = Best { cost, scale: stored, path: *path };
        }
    }
}

impl BlockEncoder {
    /// Writes the codes of a block shaped by `directions` (rank x 256 values) after `iterations` searches and returns
    /// the f16 scale bits.
    pub fn encode_shaped(&mut self, weights: &[f32], directions: &[f32], iterations: u32, codes: &mut [u8]) -> u16 {
        assert_eq!(weights.len(), BLOCK_WEIGHTS, "a whole block");
        let rank = directions.len() / BLOCK_WEIGHTS;
        assert!(rank <= MAX_RANK && directions.len() == rank * BLOCK_WEIGHTS, "whole directions");
        let vector = |r: usize, column: usize| f64::from(directions[r * BLOCK_WEIGHTS + column]);
        let weight = |column: usize| f64::from(weights[column]);
        let energy = tree_sum(|c| weight(c) * weight(c));
        let dot_weights: Vec<f64> = (0..rank).map(|r| tree_sum(|c| vector(r, c) * weight(c))).collect();
        let norms: Vec<f64> = (0..rank).map(|r| tree_sum(|c| vector(r, c) * vector(r, c))).collect();
        let mut alpha = vec![0.0f32; rank];
        let mut best = Best { cost: f64::INFINITY, scale: 0, path: [0; BLOCK_WEIGHTS] };
        let mut scale = stored_form(root_mean_square(weights) / self.root_mean_square);
        for round in 0..iterations {
            if scale <= 0.0 {
                break;
            }
            let targets: [f32; BLOCK_WEIGHTS] = std::array::from_fn(|step| {
                let column = BLOCK_WEIGHTS - 1 - step;
                let shift = |goal: f32, (r, &a): (usize, &f32)| goal + a * directions[r * BLOCK_WEIGHTS + column];
                alpha.iter().enumerate().fold(weights[column], shift) / scale
            });
            let mut path = [0u16; BLOCK_WEIGHTS];
            search_tail_biting(&self.values, (&targets, &[1.0; BLOCK_WEIGHTS]), &mut self.workspace, &mut path);
            let value = |step: usize| f64::from(self.values[usize::from(path[step])]);
            let reversed = |step: usize| BLOCK_WEIGHTS - 1 - step;
            let sums = Sums {
                cross: tree_sum(|t| weight(reversed(t)) * value(t)),
                power: tree_sum(|t| value(t) * value(t)),
                energy,
                dot_weights: dot_weights.clone(),
                dot_path: (0..rank).map(|r| tree_sum(|t| vector(r, reversed(t)) * value(t))).collect(),
            };
            best.offer(&sums, scale, &path);
            let fitted = sums.least_squares_scale();
            for (r, alpha) in alpha.iter_mut().enumerate() {
                let along = sums.dot_weights[r] - f64::from(scale) * sums.dot_path[r];
                let old = f64::from(*alpha);
                *alpha = (old + (along - old) / (1.0 + norms[r])) as f32;
            }
            best.offer(&sums, fitted, &path);
            let plain = sums.plain_scale();
            best.offer(&sums, plain, &path);
            // The search's scale is refitted once, by the plain error; later searches differ by their shift only.
            if round == 0 && stored_form(plain) > 0.0 {
                scale = stored_form(plain);
            }
        }
        // A block of zeros, or one too small for any f16 scale.
        if best.cost.is_infinite() {
            codes.fill(0);
            pack(&[0; BLOCK_WEIGHTS], codes);
            return 0;
        }
        pack(&best.path, codes);
        best.scale
    }
}
