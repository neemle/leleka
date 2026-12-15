//! `weighted`: the experts of a shard into the arm files of weighted recipes. Gate and up are aimed by the router
//! input the engine dumped; down by what that input becomes through the gate and up already written for the arm, so a
//! layer's gate and up shard must come first. Under `fix` they also leave a temporary file there for that down.

use std::path::{Path, PathBuf};

use leleka_kar_codec::expert_file::Arm;
use leleka_kar_codec::trellis::value_table::state_values;
use leleka_obs::time::{Clock as _, SystemClock};
use serde_json::json;

use crate::calibration::{ExpertRows, LayerRows};
use crate::convert::{Encoded, record};
use crate::expert_source::{Matrices, Routed, Shard};
use crate::gpu::trellis_encoder::TrellisEncoder;
use crate::output::{OutDir, sha256_hex};
use crate::planes::Planes;
use crate::recipe::Recipe;
use crate::weighted::{Family, Guide, Input, compensated, corrections, encode, gated_inputs, guide};

pub struct WeightedConverter<'gpu> {
    pub encoder: TrellisEncoder<'gpu>,
    pub out: OutDir,
    /// Where `out` is, to read back the gate and up an arm runs.
    pub root: PathBuf,
    pub calibration: PathBuf,
    pub recipes: Vec<Recipe>,
}

fn file_name(layer: usize, tensor: &str, arm: &str) -> String {
    format!("blk.{layer}.ffn_{tensor}.{arm}")
}

/// The file of the corrections a layer's gate and up leave for its down, until that down is written.
fn corrections_name(layer: usize, arm: &str) -> String {
    format!("blk.{layer}.fix.{arm}")
}

fn family(m: &Matrices) -> Family {
    Family { experts: m.experts, rows: m.shape.rows(), cols: m.shape.cols() }
}

impl WeightedConverter<'_> {
    pub fn shard(&self, shard: &Shard, layers: &[usize]) -> Result<(), String> {
        let wanted = |r: &Routed| r.of_language_model() && (layers.is_empty() || layers.contains(&r.layer));
        for routed in shard.routed().iter().filter(|r| wanted(r)) {
            let done = |recipe: &Recipe| {
                routed.tensors().iter().all(|t| self.out.has_record(&file_name(routed.layer, t, &recipe.name)))
            };
            let pending: Vec<&Recipe> = self.recipes.iter().filter(|r| !done(r)).collect();
            if pending.is_empty() {
                continue;
            }
            let start = SystemClock.now();
            let matrices = shard.read(routed)?;
            if routed.fused {
                self.gate_and_up(&matrices, &pending)?;
            } else {
                self.down(&matrices[0], &pending)?;
            }
            println!(
                "layer {} {:?}: {} arms in {:.1} s",
                routed.layer,
                routed.tensors(),
                pending.len(),
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    fn gate_and_up(&self, matrices: &[Matrices], recipes: &[&Recipe]) -> Result<(), String> {
        let first = matrices.first().ok_or("no matrices")?;
        let (cols, experts) = (first.shape.cols(), first.experts);
        let rows = LayerRows::read(&self.calibration, first.layer, cols)?;
        let references: Vec<Vec<f32>> =
            matrices.iter().map(|m| Planes::reference(&m.weights).values(&state_values())).collect();
        for recipe in recipes {
            let per_expert = rows.per_expert(experts, recipe.power)?;
            let row_weights = rows.row_weights(recipe.power);
            let input = Input::Shared { experts: &per_expert, all: &rows.input, row_weights: &row_weights };
            let guide = guide(recipe.weighting, &input, cols)?;
            self.encode_arm(matrices, recipe, &guide, &references)?;
            if let ([gate, up], Some(lambda)) = (matrices, recipe.fix) {
                self.leave_corrections([gate, up], recipe, &per_expert, lambda)?;
            }
        }
        Ok(())
    }

    /// Encodes and stores the matrices that share a guide, each beside its reference.
    fn encode_arm(
        &self,
        matrices: &[Matrices],
        recipe: &Recipe,
        guide: &Guide,
        references: &[Vec<f32>],
    ) -> Result<(), String> {
        for (m, reference) in matrices.iter().zip(references) {
            let start = SystemClock.now();
            let planes = encode(&self.encoder, family(m), &m.weights, guide)?;
            self.store(m, recipe, (&planes, start.elapsed().as_secs_f64()), reference)?;
        }
        Ok(())
    }

    /// Writes what makes up for the loss of the gate and up just written, for the layer's down.
    fn leave_corrections(
        &self,
        [gate, up]: [&Matrices; 2],
        recipe: &Recipe,
        per_expert: &[ExpertRows],
        lambda: f64,
    ) -> Result<(), String> {
        let (layer, width, blocks) = (gate.layer, gate.shape.cols(), gate.shape.blocks());
        let exact = gated_inputs(&gate.weights, &up.weights, per_expert, width);
        let written = |tensor| self.written(layer, tensor, &recipe.name, blocks);
        let got = gated_inputs(&written("gate")?, &written("up")?, per_expert, width);
        let values = corrections((&exact, &got), gate.shape.rows(), lambda)?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.out.write(&corrections_name(layer, &recipe.name), &bytes)
    }

    /// Down's target under `fix`, its own weights made up by the corrections gate and up left, and their file.
    fn made_up(&self, m: &Matrices, arm: &str) -> Result<(Vec<f32>, PathBuf), String> {
        let path = self.root.join(corrections_name(m.layer, arm));
        let file = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let values: Vec<f32> = file.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        Ok((compensated(&m.weights, &values, m.shape.cols()), path))
    }

    /// The values of a gate or up the arm has written.
    fn written(&self, layer: usize, tensor: &str, arm: &str, blocks_per_expert: usize) -> Result<Vec<f32>, String> {
        let path: PathBuf = self.root.join(file_name(layer, tensor, arm));
        let file = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(Planes::from_file(Arm::TrellisFirst, &file, blocks_per_expert)?.values(&state_values()))
    }

    fn down(&self, m: &Matrices, recipes: &[&Recipe]) -> Result<(), String> {
        // Down's columns are the gate's rows; the input is as wide as down's rows.
        let (width, hidden) = (m.shape.rows(), m.shape.cols());
        let rows = LayerRows::read(&self.calibration, m.layer, width)?;
        let reference = Planes::reference(&m.weights).values(&state_values());
        let blocks = hidden * width / leleka_kar_codec::expert_file::BLOCK_WEIGHTS;
        for recipe in recipes {
            let per_expert = rows.per_expert(m.experts, recipe.power)?;
            let gate = self.written(m.layer, "gate", &recipe.name, blocks)?;
            let up = self.written(m.layer, "up", &recipe.name, blocks)?;
            let gated: Vec<ExpertRows> = gated_inputs(&gate, &up, &per_expert, width);
            let guide = guide(recipe.weighting, &Input::Own(&gated), hidden)?;
            self.encode_down(m, recipe, &guide, &reference)?;
        }
        Ok(())
    }

    /// Encodes and stores a down under its guide, and removes the corrections it was aimed with.
    fn encode_down(&self, m: &Matrices, recipe: &Recipe, guide: &Guide, reference: &[f32]) -> Result<(), String> {
        let start = SystemClock.now();
        let made_up = recipe.fix.map(|_| self.made_up(m, &recipe.name)).transpose()?;
        let target = made_up.as_ref().map_or(&m.weights, |(target, _)| target);
        let planes = encode(&self.encoder, family(m), target, guide)?;
        self.store(m, recipe, (&planes, start.elapsed().as_secs_f64()), reference)?;
        if let Some((_, path)) = made_up {
            std::fs::remove_file(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        }
        Ok(())
    }

    fn store(
        &self,
        m: &Matrices,
        recipe: &Recipe,
        (planes, seconds): (&Planes, f64),
        reference: &[f32],
    ) -> Result<(), String> {
        let name = file_name(m.layer, m.tensor, &recipe.name);
        let file = planes.file_bytes(m.shape.blocks());
        self.out.write(&name, &file)?;
        let values = planes.values(&state_values());
        let mut record = record(m, planes.arm(), &Encoded { planes, values: &values, seconds }, reference);
        record["arm"] = json!(recipe.name);
        record["name"] = json!(name);
        record["bytes"] = json!(file.len());
        record["sha256"] = json!(sha256_hex(&file));
        record["recipe"] = json!(format!("{recipe:?}"));
        self.out.write_record(&name, &record)
    }
}

/// The experts of the listed recipes, comma separated.
pub fn recipes(list: &str) -> Result<Vec<Recipe>, String> {
    list.split(',').map(Recipe::parse).collect()
}

pub fn open<'gpu>(
    encoder: TrellisEncoder<'gpu>,
    [calibration, out]: [&Path; 2],
    recipes: Vec<Recipe>,
) -> Result<WeightedConverter<'gpu>, String> {
    let (root, calibration) = (out.to_path_buf(), calibration.to_path_buf());
    Ok(WeightedConverter { encoder, out: OutDir::open(out)?, root, calibration, recipes })
}
