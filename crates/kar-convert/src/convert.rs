//! One matrix family of one layer into its arm files: the reference, the trellis code of the weights, and the trellis
//! code of what the reference minus the first trellis stage leaves.

use leleka_kar_codec::expert_file::{Arm, file_name};
use leleka_kar_codec::trellis::value_table::state_values;
use leleka_obs::time::{Clock as _, SystemClock};
use serde_json::{Value, json};

use crate::errors::{squared_distance, squared_norm};
use crate::expert_source::{Matrices, Routed, Shard};
use crate::gpu::trellis_encoder::TrellisEncoder;
use crate::lossless::{self, Layout};
use crate::output::{OutDir, sha256_hex};
use crate::planes::Planes;

pub struct Converter<'gpu> {
    pub encoder: TrellisEncoder<'gpu>,
    pub out: OutDir,
    pub arms: Vec<Arm>,
}

/// What one arm file stands for, next to the weights it came from.
pub(crate) struct Encoded<'a> {
    pub(crate) planes: &'a Planes,
    /// The weights a model running this arm multiplies with.
    pub(crate) values: &'a [f32],
    pub(crate) seconds: f64,
}

/// A trellis stage with its decoded values.
struct Stage {
    planes: Planes,
    values: Vec<f32>,
    seconds: f64,
}

impl Converter<'_> {
    fn done(&self, layer: usize, tensor: &str) -> bool {
        self.arms.iter().all(|&arm| self.out.has_record(&file_name(layer, tensor, arm)))
    }

    /// Every routed tensor of the shard whose layer is in `layers` (all of them if it is empty).
    pub fn shard(&self, shard: &Shard, layers: &[usize]) -> Result<(), String> {
        let wanted = |r: &Routed| layers.is_empty() || layers.contains(&r.layer);
        for routed in shard.routed().iter().filter(|r| wanted(r)) {
            if routed.tensors().iter().all(|&tensor| self.done(routed.layer, tensor)) {
                continue;
            }
            for matrices in shard.read(routed)? {
                if !self.done(matrices.layer, matrices.tensor) {
                    self.matrices(&matrices)?;
                }
            }
        }
        Ok(())
    }

    fn matrices(&self, m: &Matrices) -> Result<(), String> {
        let table = state_values();
        let start = SystemClock.now();
        let planes = Planes::reference(&m.weights);
        let reference = planes.values(&table);
        let encoded = Encoded { planes: &planes, values: &reference, seconds: start.elapsed().as_secs_f64() };
        self.store(m, &encoded, &reference)?;
        if self.arms.iter().any(|&arm| arm != Arm::Reference) {
            self.trellis_arms(m, &table, &reference)?;
        }
        println!("layer {} {}: done in {:.1} s", m.layer, m.tensor, start.elapsed().as_secs_f64());
        Ok(())
    }

    fn trellis_arms(&self, m: &Matrices, table: &[i8], reference: &[f32]) -> Result<(), String> {
        let first = self.stage(table, Arm::TrellisFirst, &m.weights)?;
        let encoded = Encoded { planes: &first.planes, values: &first.values, seconds: first.seconds };
        self.store(m, &encoded, reference)?;
        if self.arms.contains(&Arm::TrellisResidual) {
            self.correction(m, table, reference, &first)?;
        }
        Ok(())
    }

    fn stage(&self, table: &[i8], arm: Arm, weights: &[f32]) -> Result<Stage, String> {
        let start = SystemClock.now();
        let planes = Planes::trellis(&self.encoder, arm, weights)?;
        let seconds = start.elapsed().as_secs_f64();
        let values = planes.values(table);
        Ok(Stage { planes, values, seconds })
    }

    fn correction(&self, m: &Matrices, table: &[i8], reference: &[f32], first: &Stage) -> Result<(), String> {
        let residual: Vec<f32> = reference.iter().zip(&first.values).map(|(r, f)| r - f).collect();
        let second = self.stage(table, Arm::TrellisResidual, &residual)?;
        let sum: Vec<f32> = first.values.iter().zip(&second.values).map(|(a, b)| a + b).collect();
        let encoded = Encoded { planes: &second.planes, values: &sum, seconds: second.seconds };
        self.store(m, &encoded, reference)
    }

    fn store(&self, m: &Matrices, encoded: &Encoded<'_>, reference: &[f32]) -> Result<(), String> {
        let arm = encoded.planes.arm();
        if !self.arms.contains(&arm) {
            return Ok(());
        }
        let name = file_name(m.layer, m.tensor, arm);
        let file = encoded.planes.file_bytes(m.shape.blocks());
        let sha256 = sha256_hex(&file);
        self.out.write(&name, &file)?;
        let mut record = record(m, arm, encoded, reference);
        record["name"] = json!(name);
        record["bytes"] = json!(file.len());
        record["sha256"] = json!(sha256);
        if arm == Arm::Reference {
            let layout = Layout { expert_bytes: m.shape.stored_bytes(arm), code_plane: m.shape.code_plane_bytes(arm) };
            record["lossless"] = lossless::measure(&file, &sha256, layout)?;
        }
        self.out.write_record(&name, &record)
    }
}

/// The errors are those of the values a model running the arm sees: for the correction, both stages together.
pub(crate) fn record(m: &Matrices, arm: Arm, encoded: &Encoded<'_>, reference: &[f32]) -> Value {
    json!({
        "arm": arm.suffix(),
        "layer": m.layer,
        "tensor": m.tensor,
        "experts": m.experts,
        "rows": m.shape.rows(),
        "cols": m.shape.cols(),
        "squared_error": squared_distance(&m.weights, encoded.values),
        "squared_norm": squared_norm(&m.weights),
        "squared_error_vs_reference": squared_distance(reference, encoded.values),
        "squared_norm_reference": squared_norm(reference),
        "encode_seconds": encoded.seconds,
    })
}
