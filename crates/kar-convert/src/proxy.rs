//! `proxy`: a layer's routed MoE output on held-out rows with encoded experts against the output with the maker's
//! weights. The quick measure to choose a recipe by; it says nothing of the answers, only of one layer's error.

use std::path::Path;

use leleka_kar_codec::trellis::value_table::state_values;

use crate::calibration::{ExpertRows, LayerRows};
use crate::check_gguf::gguf_weights;
use crate::expert_source::{Matrices, Shard};
use crate::gpu::trellis_encoder::TrellisEncoder;
use crate::linalg::times_transposed;
use crate::parallel;
use crate::planes::Planes;
use crate::recipe::Recipe;
use crate::weighted::{Family, Input, compensated, corrections, encode, gated_inputs, guide};

pub struct Proxy<'a, 'gpu> {
    pub encoder: TrellisEncoder<'gpu>,
    pub calibration: &'a Path,
    pub validation: &'a Path,
    /// The parts of an IQ3_S GGUF of the same model, for comparison.
    pub ggufs: [&'a Path; 2],
    pub recipes: Vec<Recipe>,
}

/// The gate, up and down values a model would multiply with.
type Experts = [Vec<f32>; 3];

/// The routed MoE output, rows x width: every expert's output of its rows, times the router weight.
fn output(values: &Experts, inputs: &[ExpertRows], (rows, width, hidden): (usize, usize, usize)) -> Vec<f32> {
    let [gate, up, down] = values;
    let gated = gated_inputs(gate, up, inputs, width);
    let each = down.len() / inputs.len();
    let one = |e: usize| times_transposed(&gated[e].input, &down[e * each..(e + 1) * each], hidden);
    let outputs = parallel::map(inputs.len(), one);
    let mut total = vec![0.0f32; rows * width];
    for (expert, output) in inputs.iter().zip(outputs) {
        for ((&row, &weight), y) in expert.rows.iter().zip(&expert.router_weights).zip(output.chunks_exact(width)) {
            total[row * width..(row + 1) * width].iter_mut().zip(y).for_each(|(t, &v)| *t += weight * v);
        }
    }
    total
}

fn relative(reference: &[f32], values: &[f32]) -> f64 {
    (crate::errors::squared_distance(reference, values) / crate::errors::squared_norm(reference)).sqrt()
}

/// One layer's matrices and the rows the arms are measured on.
struct Layer {
    matrices: Vec<Matrices>,
    calibration: LayerRows,
    validation: Vec<ExpertRows>,
    sizes: (usize, usize, usize),
    reference: Vec<f32>,
}

impl Layer {
    fn weights(&self) -> Experts {
        [0, 1, 2].map(|n| self.matrices[n].weights.clone())
    }

    fn family(&self, n: usize) -> Family {
        let m = &self.matrices[n];
        Family { experts: m.experts, rows: m.shape.rows(), cols: m.shape.cols() }
    }

    fn report(&self, name: &str, values: &Experts) {
        let out = output(values, &self.validation, self.sizes);
        let weights: Vec<String> = values
            .iter()
            .zip(&self.matrices)
            .map(|(v, m)| format!("{} {:.4}", m.tensor, relative(&m.weights, v)))
            .collect();
        let along = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>();
        let whole = along(&self.reference, &self.reference);
        println!(
            "layer {} {name}: output error {:.5}, kept {:.4}, size {:.4} (weights {})",
            self.matrices[0].layer,
            relative(&self.reference, &out),
            along(&self.reference, &out) / whole,
            (along(&out, &out) / whole).sqrt(),
            weights.join(", ")
        );
    }
}

impl Proxy<'_, '_> {
    fn layer(&self, shard: &Shard, layer: usize) -> Result<Layer, String> {
        let mut matrices = Vec::new();
        for routed in shard.routed().iter().filter(|r| r.layer == layer && r.of_language_model()) {
            matrices.extend(shard.read(routed)?);
        }
        if matrices.len() != 3 {
            return Err(format!("layer {layer}: the shard does not hold its gate, up and down"));
        }
        let width = matrices[0].shape.cols();
        let hidden = matrices[2].shape.cols();
        let calibration = LayerRows::read(self.calibration, layer, width)?;
        let held_out = LayerRows::read(self.validation, layer, width)?;
        let validation = held_out.per_expert(matrices[0].experts, 1.0)?;
        let sizes = (held_out.rows(), width, hidden);
        let mut out = Layer { matrices, calibration, validation, sizes, reference: Vec::new() };
        out.reference = output(&out.weights(), &out.validation, sizes);
        Ok(out)
    }

    fn gguf(&self, layer: &Layer) -> Result<Experts, String> {
        let number = layer.matrices[0].layer;
        let mut values = Vec::new();
        for m in &layer.matrices {
            let name = format!("blk.{number}.ffn_{}_exps.weight", m.tensor);
            let found = gguf_weights(self.ggufs[0], &name)
                .or_else(|first| gguf_weights(self.ggufs[1], &name).map_err(|second| format!("{first}; {second}")))?;
            values.push(found.1);
        }
        values.try_into().map_err(|_| "three tensors".to_string())
    }

    fn recipe(&self, layer: &Layer, recipe: &Recipe) -> Result<Experts, String> {
        let table = state_values();
        let (_, width, hidden) = layer.sizes;
        let experts = layer.matrices[0].experts;
        let rows = &layer.calibration;
        let per_expert = rows.per_expert(experts, recipe.power)?;
        let row_weights = rows.row_weights(recipe.power);
        let input = Input::Shared { experts: &per_expert, all: &rows.input, row_weights: &row_weights };
        let shared = guide(recipe.weighting, &input, width)?;
        let planes = |n: usize, weights: &[f32], guide| -> Result<Vec<f32>, String> {
            let made: Planes = encode(&self.encoder, layer.family(n), weights, guide)?;
            Ok(made.values(&table))
        };
        let [first, second, third] = layer.weights();
        let (gate, up) = (planes(0, &first, &shared)?, planes(1, &second, &shared)?);
        let gated = gated_inputs(&gate, &up, &per_expert, width);
        let own = guide(recipe.weighting, &Input::Own(&gated), hidden)?;
        let target = match recipe.fix {
            Some(lambda) => {
                let exact = gated_inputs(&first, &second, &per_expert, width);
                compensated(&third, &corrections((&exact, &gated), hidden, lambda)?, hidden)
            }
            None => third,
        };
        let down = planes(2, &target, &own)?;
        Ok([gate, up, down])
    }

    pub fn run(&self, shard: &Shard, layers: &[usize]) -> Result<(), String> {
        let table = state_values();
        for &number in layers {
            let layer = self.layer(shard, number)?;
            let int8 = [0, 1, 2].map(|n| Planes::reference(&layer.matrices[n].weights).values(&table));
            layer.report("int8", &int8);
            match self.gguf(&layer) {
                Ok(values) => layer.report("gguf", &values),
                Err(why) => println!("layer {number} gguf: not compared: {why}"),
            }
            for recipe in &self.recipes {
                layer.report(&recipe.name, &self.recipe(&layer, recipe)?);
            }
        }
        Ok(())
    }
}
