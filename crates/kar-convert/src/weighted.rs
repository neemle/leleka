//! Encoding a family of expert matrices so that the error the input sees is small, not the error of the weights.

use leleka_kar_codec::expert_file::{Arm, BLOCK_WEIGHTS};
use leleka_kar_codec::trellis::BLOCK_CODE_BYTES;

use crate::calibration::ExpertRows;
use crate::gpu::trellis_encoder::{Shaping, TrellisEncoder};
use crate::linalg::{dot, second_moment_matrix, shaped_metric, times_transposed, trailing_factor};
use crate::parallel::{self, zip_chunks};
use crate::planes::Planes;
use crate::recipe::{Shaped, Weighting};

/// What the matrices of one family are weighted by.
pub enum Guide {
    /// Every expert's column importance.
    Columns(Vec<Vec<f32>>),
    /// Trailing factors of the input's second-moment matrix: one for all experts, or one each.
    Factors(Vec<Vec<f32>>, Option<Shaped>),
}

/// The input of one family, as far as its guide needs it.
pub enum Input<'a> {
    /// One input for all experts (gate and up): each expert's share of it, and the whole with each row's weight.
    Shared { experts: &'a [ExpertRows], all: &'a [f32], row_weights: &'a [f32] },
    /// Every expert's own input (down).
    Own(&'a [ExpertRows]),
}

/// The sum of `weight * x^2` of every column, and the sum of the weights.
fn square_sums(rows: &ExpertRows, cols: usize) -> (Vec<f64>, f64) {
    let mut sums = vec![0.0f64; cols];
    let mut total = 0.0f64;
    for (row, &weight) in rows.input.chunks_exact(cols).zip(&rows.weights) {
        for (sum, &x) in sums.iter_mut().zip(row) {
            *sum += f64::from(weight) * f64::from(x) * f64::from(x);
        }
        total += f64::from(weight);
    }
    (sums, total)
}

/// Every expert's importance, mean 1. The prior an expert's moments are blended with is the layer's moments column by
/// column where the experts share their input, and flat where every expert has its own.
fn columns(experts: &[ExpertRows], cols: usize, (alpha, damp, tau): (f32, f32, f32), shared: bool) -> Vec<Vec<f32>> {
    let sums = parallel::map(experts.len(), |e| square_sums(&experts[e], cols));
    let total: f64 = sums.iter().map(|(_, total)| total).sum();
    let mut layer = vec![0.0f64; cols];
    for (column, value) in layer.iter_mut().enumerate() {
        *value = sums.iter().map(|(sums, _)| sums[column]).sum::<f64>() / total;
    }
    if !shared {
        let flat = layer.iter().sum::<f64>() / cols as f64;
        layer.fill(flat);
    }
    let importance = |e: usize| {
        let (sums, total) = &sums[e];
        let count = experts[e].weights.len() as f64;
        let own = |c: usize| if *total > 0.0 { sums[c] / total } else { layer[c] };
        let prior = f64::from(tau);
        let moments: Vec<f64> = (0..cols)
            .map(|c| if count + prior > 0.0 { (count * own(c) + prior * layer[c]) / (count + prior) } else { layer[c] })
            .collect();
        let mean = moments.iter().sum::<f64>() / cols as f64;
        let raw: Vec<f64> = moments
            .iter()
            .map(|m| if mean > 0.0 { (m / mean).powf(f64::from(alpha)) + f64::from(damp) } else { 1.0 })
            .collect();
        let scale = raw.iter().sum::<f64>() / cols as f64;
        raw.iter().map(|v| (v / scale) as f32).collect::<Vec<f32>>()
    };
    parallel::map(experts.len(), importance)
}

pub fn guide(weighting: Weighting, input: &Input<'_>, cols: usize) -> Result<Guide, String> {
    Ok(match (weighting, input) {
        (Weighting::Diagonal { alpha, damp, tau }, Input::Shared { experts, .. }) => {
            Guide::Columns(columns(experts, cols, (alpha, damp, tau), true))
        }
        (Weighting::Diagonal { alpha, damp, tau }, Input::Own(experts)) => {
            Guide::Columns(columns(experts, cols, (alpha, damp, tau), false))
        }
        (Weighting::Carried { damp, own: None, shaping, .. }, Input::Shared { all, row_weights, .. }) => {
            let h = second_moment_matrix(all, row_weights, cols, true);
            Guide::Factors(vec![trailing_factor(&h, cols, damp)?], shaping)
        }
        (Weighting::Carried { damp, own: Some(prior), shaping, .. }, Input::Shared { experts, all, row_weights }) => {
            let layer = second_moment_matrix(all, row_weights, cols, true);
            let factor = |e: usize| {
                let mut h = second_moment_matrix(&experts[e].input, &experts[e].weights, cols, false);
                let count = experts[e].weights.len() as f64;
                let whole = (count + prior).max(f64::MIN_POSITIVE);
                h.iter_mut().zip(&layer).for_each(|(own, &all)| *own = (count * *own + prior * all) / whole);
                trailing_factor(&h, cols, damp)
            };
            let factors = parallel::map(experts.len(), factor).into_iter().collect::<Result<_, _>>()?;
            Guide::Factors(factors, shaping)
        }
        (Weighting::Carried { damp, down, shaping, .. }, Input::Own(experts)) => {
            let damp = down.unwrap_or(damp);
            let factor = |e: usize| {
                let h = second_moment_matrix(&experts[e].input, &experts[e].weights, cols, false);
                trailing_factor(&h, cols, damp)
            };
            let factors = parallel::map(experts.len(), factor).into_iter().collect::<Result<_, _>>()?;
            Guide::Factors(factors, shaping)
        }
    })
}

/// `down`'s input: every expert's `silu(gate x) * up x` of its own rows, with the gate and up a model would run.
pub fn gated_inputs(gate: &[f32], up: &[f32], experts: &[ExpertRows], cols: usize) -> Vec<ExpertRows> {
    let weights = gate.len() / experts.len();
    let one = |e: usize| {
        let at = e * weights..(e + 1) * weights;
        let rows = &experts[e];
        let gates = times_transposed(&rows.input, &gate[at.clone()], cols);
        let ups = times_transposed(&rows.input, &up[at], cols);
        let silu = |x: f32| x / (1.0 + (-x).exp());
        ExpertRows {
            input: gates.iter().zip(&ups).map(|(&g, &u)| silu(g) * u).collect(),
            weights: rows.weights.clone(),
            rows: rows.rows.clone(),
            router_weights: rows.router_weights.clone(),
        }
    };
    parallel::map(experts.len(), one)
}

/// The sizes of a family: experts of `rows x cols`.
#[derive(Clone, Copy)]
pub struct Family {
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Counts every weight of a block `1 + large * (w / rms)^2` times what `importance` says.
fn favour_large(importance: &mut [f32], weights: &[f32], large: f32) {
    let mean = weights.iter().map(|w| w * w).sum::<f32>() / weights.len() as f32;
    if large > 0.0 && mean > 0.0 {
        importance.iter_mut().zip(weights).for_each(|(d, w)| *d *= 1.0 + large * (w * w / mean));
    }
}

/// What a weight's error counts beyond its expert's guide.
#[derive(Clone, Copy)]
pub struct Counts<'a> {
    pub guide: &'a Guide,
    pub large: f32,
    /// A multiplier for every weight.
    pub active: Option<&'a [f32]>,
}

/// The first trellis stage of `weights` under `counts`.
pub fn encode(
    encoder: &TrellisEncoder<'_>,
    family: Family,
    weights: &[f32],
    counts: Counts<'_>,
) -> Result<Planes, String> {
    match counts.guide {
        Guide::Columns(importance) => {
            let mut all = Vec::with_capacity(weights.len());
            for expert in importance {
                (0..family.rows).for_each(|_| all.extend_from_slice(expert));
            }
            Planes::weighted(encoder, Arm::TrellisFirst, weights, &all)
        }
        Guide::Factors(factors, shaping) => carried(encoder, family, weights, (factors, *shaping), counts),
    }
}

/// Block `b`'s own part of a factor, and what it counts each of its columns.
fn diagonal_block(factor: &[f32], cols: usize, block: usize) -> (Vec<f32>, Vec<f32>) {
    let first = block * BLOCK_WEIGHTS;
    let part: Vec<f32> = (0..BLOCK_WEIGHTS)
        .flat_map(|i| factor[(first + i) * cols + first..(first + i) * cols + first + BLOCK_WEIGHTS].to_vec())
        .collect();
    let mut importance = vec![0.0f32; BLOCK_WEIGHTS];
    for row in part.chunks_exact(BLOCK_WEIGHTS) {
        importance.iter_mut().zip(row).for_each(|(sum, &v)| *sum += v * v);
    }
    let mean = importance.iter().sum::<f32>() / BLOCK_WEIGHTS as f32;
    importance.iter_mut().for_each(|v| *v /= mean);
    (part, importance)
}

/// Encodes block by block along the columns, aiming each at its weights plus what the errors before it leave.
fn carried(
    encoder: &TrellisEncoder<'_>,
    family: Family,
    weights: &[f32],
    (factors, shaping): (&[Vec<f32>], Option<Shaped>),
    Counts { large, active, .. }: Counts<'_>,
) -> Result<Planes, String> {
    let (cols, width) = (family.cols, BLOCK_WEIGHTS);
    let (rows, per_row) = (family.experts * family.rows, cols / width);
    let factor_of = |expert: usize| if factors.len() == 1 { 0 } else { expert };
    let mut codes = vec![0u8; rows * per_row * BLOCK_CODE_BYTES];
    let mut scales = vec![0u16; rows * per_row];
    let mut errors = vec![0.0f32; rows * cols];
    let table = leleka_kar_codec::trellis::value_table::state_values();
    for block in 0..per_row {
        let first = block * width;
        let parts: Vec<(Vec<f32>, Vec<f32>)> =
            parallel::map(factors.len(), |f| diagonal_block(&factors[f], cols, block));
        let mut targets = vec![0.0f32; rows * width];
        zip_chunks((&errors, cols), (&mut targets, width), |row, errors, target| {
            let which = factor_of(row / family.rows);
            let (factor, part) = (&factors[which], &parts[which].0);
            let mut carry = [0.0f32; BLOCK_WEIGHTS];
            for i in 0..width {
                let line = &factor[(first + i) * cols..(first + i) * cols + first];
                let rest = dot(line, &errors[..first]) - dot(&part[i * width..i * width + i], &carry[..i]);
                carry[i] = rest / part[i * width + i];
            }
            let own = &weights[row * cols + first..row * cols + first + width];
            target.iter_mut().zip(own).zip(&carry).for_each(|((t, &w), &c)| *t = w + c);
        });
        let mut block_codes = vec![0u8; rows * BLOCK_CODE_BYTES];
        let mut block_scales = vec![0u16; rows];
        let mut importance = Vec::with_capacity(rows * width);
        if let Some(Shaped { rank, iterations }) = shaping {
            let metrics = parallel::map(parts.len(), |f| shaped_metric(&parts[f].0, width, rank));
            (0..rows).for_each(|row| importance.extend_from_slice(&metrics[factor_of(row / family.rows)].0));
            let directions: Vec<f32> = metrics.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            let which: Vec<u32> = (0..rows).map(|row| factor_of(row / family.rows) as u32).collect();
            let shaping = Shaping { directions: &directions, rank, which: &which, iterations };
            encoder.encode_shaped((&targets, &importance), &shaping, &mut block_codes, &mut block_scales)?;
        } else {
            (0..rows).for_each(|row| importance.extend_from_slice(&parts[factor_of(row / family.rows)].1));
            zip_chunks((weights, cols), (&mut importance, width), |row, own, counts| {
                if let Some(active) = active {
                    let multipliers = &active[row * cols + first..row * cols + first + width];
                    counts.iter_mut().zip(multipliers).for_each(|(d, &m)| *d *= m);
                    let mean = counts.iter().sum::<f32>() / width as f32;
                    counts.iter_mut().for_each(|d| *d = (*d / mean).max(1e-3));
                }
                favour_large(counts, &own[first..first + width], large);
            });
            encoder.encode_weighted((&targets, &importance), &mut block_codes, &mut block_scales)?;
        }
        for (row, (code, &scale)) in block_codes.chunks_exact(BLOCK_CODE_BYTES).zip(&block_scales).enumerate() {
            let at = row * per_row + block;
            codes[at * BLOCK_CODE_BYTES..(at + 1) * BLOCK_CODE_BYTES].copy_from_slice(code);
            scales[at] = scale;
        }
        let values = Planes::from_blocks(Arm::TrellisFirst, block_codes, block_scales).values(&table);
        zip_chunks((&values, width), (&mut errors, cols), |row, values, errors| {
            let own = &weights[row * cols + first..row * cols + first + width];
            let to = &mut errors[first..first + width];
            to.iter_mut().zip(own).zip(values).for_each(|((e, &w), &q)| *e = w - q);
        });
    }
    Ok(Planes::from_blocks(Arm::TrellisFirst, codes, scales))
}
