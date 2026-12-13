//! How much a column counts for one neuron of gate or up. A neuron's error `e . x` reaches the output only as far as
//! the neuron is active: for an up row `silu(gate x)` times its error, for a gate row `silu'(gate x) (up x)` times it.
//! So column `j` of row `i` counts the second moment of `x_j` under that activity, over its plain second moment.

use crate::calibration::ExpertRows;
use crate::linalg::{dot, times_transposed};
use crate::parallel;

/// The multipliers of gate and of up, `experts * neurons x cols` each, to the power `gamma`.
pub fn multipliers(gate: &[f32], up: &[f32], experts: &[ExpertRows], cols: usize, gamma: f32) -> [Vec<f32>; 2] {
    let each = gate.len() / experts.len();
    let one = |e: usize| {
        let at = e * each..(e + 1) * each;
        expert(&gate[at.clone()], &up[at], &experts[e], cols, gamma)
    };
    let mut out = [Vec::with_capacity(gate.len()), Vec::with_capacity(up.len())];
    for [gate, up] in parallel::map(experts.len(), one) {
        out[0].extend(gate);
        out[1].extend(up);
    }
    out
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

fn expert(gate: &[f32], up: &[f32], rows: &ExpertRows, cols: usize, gamma: f32) -> [Vec<f32>; 2] {
    let (count, neurons) = (rows.weights.len(), gate.len() / cols);
    if count == 0 {
        return [vec![1.0; neurons * cols], vec![1.0; neurons * cols]];
    }
    let gates = times_transposed(&rows.input, gate, cols);
    let ups = times_transposed(&rows.input, up, cols);
    let slope = |g: f32| sigmoid(g) + g * sigmoid(g) * (1.0 - sigmoid(g));
    // The squared activity of every neuron (the outer index) over the rows, times the row's weight.
    let squared = |activity: &dyn Fn(f32, f32) -> f32| {
        let mut out = vec![0.0f32; neurons * count];
        for t in 0..count {
            for i in 0..neurons {
                let a = activity(gates[t * neurons + i], ups[t * neurons + i]);
                out[i * count + t] = a * a * rows.weights[t];
            }
        }
        out
    };
    let of_gate = squared(&|g, u| slope(g) * u);
    let of_up = squared(&|g, _| g * sigmoid(g));
    // The squared input, columns as the outer index.
    let mut inputs = vec![0.0f32; cols * count];
    for (t, row) in rows.input.chunks_exact(cols).enumerate() {
        for (j, &x) in row.iter().enumerate() {
            inputs[j * count + t] = x * x;
        }
    }
    let total: f32 = rows.weights.iter().sum();
    let plain: Vec<f32> = inputs.chunks_exact(count).map(|c| dot(c, &rows.weights) / total).collect();
    let ratio = |activity: &[f32]| {
        let mut moments = times_transposed(activity, &inputs, count);
        for (row, activity) in moments.chunks_exact_mut(cols).zip(activity.chunks_exact(count)) {
            let whole: f32 = activity.iter().sum();
            for (value, &plain) in row.iter_mut().zip(&plain) {
                *value = if whole > 0.0 && plain > 0.0 { (*value / whole / plain).powf(gamma) } else { 1.0 };
            }
        }
        moments
    };
    [ratio(&of_gate), ratio(&of_up)]
}
