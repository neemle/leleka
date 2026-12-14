//! Encoding a family of expert matrices so that the error the input sees is small, not the error of the weights.

use leleka_kar_codec::expert_file::{Arm, BLOCK_WEIGHTS};
use leleka_kar_codec::trellis::BLOCK_CODE_BYTES;

use crate::calibration::ExpertRows;
use crate::gpu::trellis_encoder::TrellisEncoder;
use crate::linalg::{dot, ridge, second_moment_matrix, times_transposed, trailing_factor};
use crate::parallel::{self, zip_chunks};
use crate::planes::Planes;
use crate::recipe::Weighting;

/// What the matrices of one family are weighted by.
pub enum Guide {
    /// Every expert's column importance.
    Columns(Vec<Vec<f32>>),
    /// Trailing factors of the input's second-moment matrix: one for all experts, or one each.
    Factors(Vec<Vec<f32>>),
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

/// Every expert's factor of its own second-moment matrix, blended with `prior` rows of a matrix of the whole layer.
fn own_factors(experts: &[ExpertRows], cols: usize, damp: f64, blend: Option<(&[f64], f64)>) -> Result<Guide, String> {
    let factor = |e: usize| {
        let mut h = second_moment_matrix(&experts[e].input, &experts[e].weights, cols, false);
        if let Some((layer, prior)) = blend {
            let count = experts[e].weights.len() as f64;
            let whole = (count + prior).max(f64::MIN_POSITIVE);
            h.iter_mut().zip(layer).for_each(|(own, &all)| *own = (count * *own + prior * all) / whole);
        }
        trailing_factor(&h, cols, damp)
    };
    Ok(Guide::Factors(parallel::map(experts.len(), factor).into_iter().collect::<Result<_, _>>()?))
}

pub fn guide(weighting: Weighting, input: &Input<'_>, cols: usize) -> Result<Guide, String> {
    Ok(match (weighting, input) {
        (Weighting::Diagonal { alpha, damp, tau }, Input::Shared { experts, .. }) => {
            Guide::Columns(columns(experts, cols, (alpha, damp, tau), true))
        }
        (Weighting::Diagonal { alpha, damp, tau }, Input::Own(experts)) => {
            Guide::Columns(columns(experts, cols, (alpha, damp, tau), false))
        }
        (Weighting::Carried { damp, own: None }, Input::Shared { all, row_weights, .. }) => {
            let h = second_moment_matrix(all, row_weights, cols, true);
            Guide::Factors(vec![trailing_factor(&h, cols, damp)?])
        }
        (Weighting::Carried { damp, own: Some(prior) }, Input::Shared { experts, all, row_weights }) => {
            let layer = second_moment_matrix(all, row_weights, cols, true);
            own_factors(experts, cols, damp, Some((&layer, prior)))?
        }
        (Weighting::Carried { damp, .. }, Input::Own(experts)) => own_factors(experts, cols, damp, None)?,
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

/// What makes up for the error of the input `down` gets: every expert's `M`, `cols x cols`, with which `M z` is the
/// ridge prediction of `exact - got` from the input `z` it gets.
pub fn corrections((exact, got): (&[ExpertRows], &[ExpertRows]), cols: usize, lambda: f64) -> Result<Vec<f32>, String> {
    let one = |e: usize| {
        let missing: Vec<f32> = exact[e].input.iter().zip(&got[e].input).map(|(&a, &b)| a - b).collect();
        ridge(&got[e].input, &missing, &got[e].weights, cols, lambda)
    };
    let parts: Vec<Vec<f32>> = parallel::map(got.len(), one).into_iter().collect::<Result<_, _>>()?;
    Ok(parts.concat())
}

/// What `down` is aimed at so that the input it gets gives what its own weights give on the maker's input: every
/// expert's `down (I + M)`.
pub fn compensated(down: &[f32], corrections: &[f32], cols: usize) -> Vec<f32> {
    let experts = corrections.len() / (cols * cols);
    let each = down.len() / experts;
    let one = |e: usize| {
        let m = &corrections[e * cols * cols..(e + 1) * cols * cols];
        let transposed: Vec<f32> = (0..cols * cols).map(|n| m[(n % cols) * cols + n / cols]).collect();
        let own = &down[e * each..(e + 1) * each];
        let added = times_transposed(own, &transposed, cols);
        own.iter().zip(&added).map(|(&d, &a)| d + a).collect::<Vec<f32>>()
    };
    parallel::map(experts, one).concat()
}

/// The sizes of a family: experts of `rows x cols`.
#[derive(Clone, Copy)]
pub struct Family {
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
}

/// The first trellis stage of `weights` under `guide`.
pub fn encode(encoder: &TrellisEncoder<'_>, family: Family, weights: &[f32], guide: &Guide) -> Result<Planes, String> {
    match guide {
        Guide::Columns(importance) => {
            let mut all = Vec::with_capacity(weights.len());
            for expert in importance {
                (0..family.rows).for_each(|_| all.extend_from_slice(expert));
            }
            Planes::weighted(encoder, Arm::TrellisFirst, weights, &all)
        }
        Guide::Factors(factors) => carried(encoder, family, weights, factors),
    }
}

/// Block `b`'s own part of a factor, and what it counts each of its columns.
fn diagonal_block(factor: &[f32], cols: usize, block: usize) -> (Vec<f32>, Vec<f32>) {
    let first = block * BLOCK_WEIGHTS;
    let part: Vec<f32> = (0..BLOCK_WEIGHTS)
        .flat_map(|i| factor[(first + i) * cols + first..(first + i) * cols + first + BLOCK_WEIGHTS].to_vec())
        .collect();
    let mut importance = vec![0.0f32; BLOCK_WEIGHTS];
    for row in part.as_chunks::<BLOCK_WEIGHTS>().0 {
        importance.iter_mut().zip(row).for_each(|(sum, &v)| *sum += v * v);
    }
    let mean = importance.iter().sum::<f32>() / BLOCK_WEIGHTS as f32;
    importance.iter_mut().for_each(|v| *v /= mean);
    (part, importance)
}

/// One block of 256 columns of a family being encoded from its factors.
struct ColumnBlock<'a> {
    family: Family,
    /// One factor for all experts, or one each.
    factors: &'a [Vec<f32>],
    /// Every factor's own part of this block and what it counts each column.
    parts: Vec<(Vec<f32>, Vec<f32>)>,
    first: usize,
}

impl<'a> ColumnBlock<'a> {
    fn new(family: Family, factors: &'a [Vec<f32>], block: usize) -> Self {
        let parts = parallel::map(factors.len(), |f| diagonal_block(&factors[f], family.cols, block));
        Self { family, factors, parts, first: block * BLOCK_WEIGHTS }
    }

    fn factor_of(&self, row: usize) -> usize {
        if self.factors.len() == 1 { 0 } else { row / self.family.rows }
    }

    fn rows(&self) -> usize {
        self.family.experts * self.family.rows
    }

    /// What every row aims at: its weights plus what the errors before this block leave to repair.
    fn targets(&self, weights: &[f32], errors: &[f32]) -> Vec<f32> {
        let (cols, width, first) = (self.family.cols, BLOCK_WEIGHTS, self.first);
        let mut targets = vec![0.0f32; self.rows() * width];
        zip_chunks((errors, cols), (&mut targets, width), |row, errors, target| {
            let which = self.factor_of(row);
            let (factor, part) = (&self.factors[which], &self.parts[which].0);
            let mut carry = [0.0f32; BLOCK_WEIGHTS];
            for i in 0..width {
                let line = &factor[(first + i) * cols..(first + i) * cols + first];
                let rest = dot(line, &errors[..first]) - dot(&part[i * width..i * width + i], &carry[..i]);
                carry[i] = rest / part[i * width + i];
            }
            let own = &weights[row * cols + first..row * cols + first + width];
            target.iter_mut().zip(own).zip(&carry).for_each(|((t, &w), &c)| *t = w + c);
        });
        targets
    }

    fn importance(&self) -> Vec<f32> {
        (0..self.rows()).flat_map(|row| self.parts[self.factor_of(row)].1.iter().copied()).collect()
    }

    /// Writes the errors the block's values leave into its columns of `errors`.
    fn note_errors(&self, weights: &[f32], values: &[f32], errors: &mut [f32]) {
        let (cols, width, first) = (self.family.cols, BLOCK_WEIGHTS, self.first);
        zip_chunks((values, width), (errors, cols), |row, values, errors| {
            let own = &weights[row * cols + first..row * cols + first + width];
            let to = &mut errors[first..first + width];
            to.iter_mut().zip(own).zip(values).for_each(|((e, &w), &q)| *e = w - q);
        });
    }
}

/// Puts the codes and scales of a column block, row by row, at their places among a matrix's blocks.
fn place((block_codes, block_scales): (&[u8], &[u16]), (codes, scales): (&mut [u8], &mut [u16]), at: (usize, usize)) {
    let (block, per_row) = at;
    let rows = block_codes.as_chunks::<BLOCK_CODE_BYTES>().0.iter().zip(block_scales);
    for (row, (code, &scale)) in rows.enumerate() {
        let at = row * per_row + block;
        codes[at * BLOCK_CODE_BYTES..(at + 1) * BLOCK_CODE_BYTES].copy_from_slice(code);
        scales[at] = scale;
    }
}

/// Encodes block by block along the columns, aiming each at its weights plus what the errors before it leave.
fn carried(
    encoder: &TrellisEncoder<'_>,
    family: Family,
    weights: &[f32],
    factors: &[Vec<f32>],
) -> Result<Planes, String> {
    let (rows, per_row) = (family.experts * family.rows, family.cols / BLOCK_WEIGHTS);
    let mut codes = vec![0u8; rows * per_row * BLOCK_CODE_BYTES];
    let mut scales = vec![0u16; rows * per_row];
    let mut errors = vec![0.0f32; rows * family.cols];
    let table = leleka_kar_codec::trellis::value_table::state_values();
    for block in 0..per_row {
        let column = ColumnBlock::new(family, factors, block);
        let targets = column.targets(weights, &errors);
        let mut block_codes = vec![0u8; rows * BLOCK_CODE_BYTES];
        let mut block_scales = vec![0u16; rows];
        encoder.encode_weighted((&targets, &column.importance()), &mut block_codes, &mut block_scales)?;
        place((&block_codes, &block_scales), (&mut codes, &mut scales), (block, per_row));
        let values = Planes::from_blocks(Arm::TrellisFirst, block_codes, block_scales).values(&table);
        column.note_errors(weights, &values, &mut errors);
    }
    Ok(Planes::from_blocks(Arm::TrellisFirst, codes, scales))
}
