//! `spectrum`: how much of a layer's router input lies in few directions, which is what noise shaping can use.

use std::path::Path;

use crate::calibration::LayerRows;
use crate::linalg::{dot, leading_directions, second_moment_matrix};

const DIRECTIONS: usize = 64;

pub fn run(dump: &Path, layer: usize, cols: usize) -> Result<(), String> {
    let rows = LayerRows::read(dump, layer, cols)?;
    let weights = rows.row_weights(2.0);
    let h: Vec<f32> =
        second_moment_matrix(&rows.input, &weights, cols, true).into_iter().map(|v| v as f32).collect();
    let trace: f32 = (0..cols).map(|i| h[i * cols + i]).sum();
    let mut mean = vec![0.0f32; cols];
    let total: f32 = weights.iter().sum();
    for (row, &weight) in rows.input.chunks_exact(cols).zip(&weights) {
        mean.iter_mut().zip(row).for_each(|(m, &x)| *m += weight * x / total);
    }
    let mut largest: Vec<f32> = (0..cols).map(|i| h[i * cols + i]).collect();
    largest.sort_by(|a, b| b.total_cmp(a));
    let (_, values) = leading_directions(&h, cols, DIRECTIONS, 30);
    let share = |n: usize| values[..n].iter().sum::<f32>() / trace;
    let top = |n: usize| largest[..n].iter().sum::<f32>() / trace;
    println!(
        "layer {layer}: mean^2 {:.3} of the trace; leading directions 1 {:.3}, 4 {:.3}, 16 {:.3}, 64 {:.3}; \
         largest columns 1 {:.3}, 4 {:.3}, 16 {:.3}, 64 {:.3}",
        dot(&mean, &mean) / trace,
        share(1),
        share(4),
        share(16),
        share(64),
        top(1),
        top(4),
        top(16),
        top(64),
    );
    Ok(())
}
