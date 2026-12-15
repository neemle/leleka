//! The routed-expert matrices of a safetensors shard, BF16. A layer's experts are two tensors: `down_proj` (experts,
//! rows, cols) and `gate_up_proj` (experts, 2 rows, cols), whose first half of every expert's rows is the gate and
//! whose second half is the up matrix (checked against a GGUF of the same model, which keeps them apart).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use leleka_kar_codec::expert_file::ExpertShape;
use leleka_offline_tools::safetensors;
use serde_json::{Map, Value};

const FUSED: &str = ".mlp.experts.gate_up_proj";
const DOWN: &str = ".mlp.experts.down_proj";

/// The layer of a routed-expert tensor name, and whether it is the fused gate and up.
pub fn routed_name(name: &str) -> Option<(usize, bool)> {
    let fused = name.ends_with(FUSED);
    if !fused && !name.ends_with(DOWN) {
        return None;
    }
    let after = &name[name.find(".layers.")? + ".layers.".len()..];
    let layer = after[..after.find('.')?].parse().ok()?;
    Some((layer, fused))
}

/// `experts` matrices of one kind of one layer.
pub struct Matrices {
    pub layer: usize,
    pub tensor: &'static str,
    pub experts: usize,
    pub shape: ExpertShape,
    /// Experts, then rows, then columns.
    pub weights: Vec<f32>,
}

/// One routed-expert tensor of a shard.
pub struct Routed {
    pub layer: usize,
    pub fused: bool,
    name: String,
}

impl Routed {
    /// False for the experts of the multi-token predictor, whose layer numbers repeat the model's.
    pub fn of_language_model(&self) -> bool {
        self.name.starts_with("model.")
    }

    /// The names of the matrices it holds.
    pub fn tensors(&self) -> &'static [&'static str] {
        if self.fused { &["gate", "up"] } else { &["down"] }
    }
}

pub struct Shard {
    path: PathBuf,
    header: Map<String, Value>,
    data_start: u64,
}

impl Shard {
    pub fn open(path: &Path) -> Result<Self, String> {
        let (header, data_start) = safetensors::header(path).map_err(|error| error.to_string())?;
        Ok(Self { path: path.to_path_buf(), header, data_start })
    }

    /// The routed-expert tensors, by layer, gate and up before down.
    pub fn routed(&self) -> Vec<Routed> {
        let mut found: Vec<Routed> = self
            .header
            .keys()
            .filter_map(|name| routed_name(name).map(|(layer, fused)| Routed { layer, fused, name: name.clone() }))
            .collect();
        found.sort_by_key(|r| (r.layer, !r.fused));
        found
    }

    /// The matrices of one routed tensor: gate and up, or down.
    pub fn read(&self, routed: &Routed) -> Result<Vec<Matrices>, String> {
        let name = &routed.name;
        let meta = safetensors::tensor(&self.header, name).map_err(|error| error.to_string())?;
        let [experts, rows, cols] = meta.shape[..] else { return Err(format!("{name}: not three dimensions")) };
        if meta.dtype != "BF16" || meta.end.checked_sub(meta.start) != Some(experts * rows * cols * 2) {
            return Err(format!("{name}: not BF16 data of its shape"));
        }
        let weights = self.values(meta.start, meta.end - meta.start)?;
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(format!("{name} holds non-finite values"));
        }
        split(routed, [experts as usize, rows as usize, cols as usize], weights)
    }

    fn values(&self, start: u64, length: u64) -> Result<Vec<f32>, String> {
        let io = |error: std::io::Error| format!("{}: {error}", self.path.display());
        let mut file = File::open(&self.path).map_err(io)?;
        file.seek(SeekFrom::Start(self.data_start + start)).map_err(io)?;
        let mut bytes = vec![0u8; length as usize];
        file.read_exact(&mut bytes).map_err(io)?;
        let widen = |pair: &[u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
        Ok(bytes.as_chunks::<2>().0.iter().map(widen).collect())
    }
}

fn split(routed: &Routed, [experts, rows, cols]: [usize; 3], weights: Vec<f32>) -> Result<Vec<Matrices>, String> {
    let names = routed.tensors();
    let halves = names.len();
    if rows % halves != 0 {
        return Err(format!("layer {}: an odd number of fused rows", routed.layer));
    }
    let shape = ExpertShape::new(rows / halves, cols)?;
    let matrices = |half: usize| {
        let part = |expert: &[f32]| expert[half * shape.weights()..(half + 1) * shape.weights()].to_vec();
        let weights = if halves == 1 { Vec::new() } else { weights.chunks(rows * cols).flat_map(part).collect() };
        Matrices { layer: routed.layer, tensor: names[half], experts, shape, weights }
    };
    let mut out: Vec<Matrices> = (0..halves).map(matrices).collect();
    if halves == 1 {
        out[0].weights = weights;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::routed_name;

    #[test]
    fn only_routed_expert_tensors_are_recognised() {
        let fused = "model.language_model.layers.12.mlp.experts.gate_up_proj";
        assert_eq!(routed_name(fused), Some((12, true)));
        assert_eq!(routed_name("model.layers.3.mlp.experts.down_proj"), Some((3, false)));
        assert_eq!(routed_name("model.layers.3.mlp.shared_expert.down_proj"), None);
    }
}
