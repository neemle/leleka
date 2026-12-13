//! Routed experts served from separate per-tensor weight files instead of the GGUF expert tensors.
//!
//! One file holds one expert tensor of one layer: the experts in index order, each as a code plane followed by a scale
//! plane, the weights in blocks of 256 along a row (row-major block order), one f16 scale per block. The stages of a
//! tensor are summed (a base and an optional correction), and the result is stored in the form asked for
//! (`ServedExpertForm`): GGML Q8_0 (one f16 scale and 32 int8 per block of 32), which carries int8 with a scale per 256
//! without loss, or the trellis codes themselves, row by row (`trellis_rows`), which the kernels decode as they
//! multiply. All expert tensors of the trunk end up in one anonymous memory file that takes the place of shard 0 for
//! every expert read.

mod expert_image;
mod q8_expert;
mod trellis_block;
mod trellis_rows;

#[cfg(test)]
mod tests;

use super::{BindingError, LayerRole, Qwen4ExpArtifact, TensorRole, VerifiedGgufFile, compiled_shapes};
use std::path::PathBuf;

pub use trellis_block::{decode as decode_trellis_block, gaussian_levels as trellis_levels};
pub use trellis_rows::{TRELLIS_BLOCK_BYTES, trellis_rows};

/// How the weights of one stage file are coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertStageCodec {
    /// 256 int8 per block; weight = int8 * scale.
    Int8,
    /// 96 bytes of 3-bit trellis symbols per block; weight = table[state] * scale.
    Trellis,
}

/// One weight file of one expert tensor.
#[derive(Clone, Debug)]
pub struct ExpertStageFile {
    pub path: PathBuf,
    pub codec: ExpertStageCodec,
}

/// The files that replace one routed-expert tensor; the weights of the stages add up.
#[derive(Clone, Debug)]
pub struct ExpertTensorFiles {
    pub layer: u8,
    pub role: LayerRole,
    /// The matrix of one expert as the files declare it; checked against the model's tensor.
    pub rows: u64,
    pub columns: u64,
    pub stages: Vec<ExpertStageFile>,
}

/// What the attached expert bank is made of.
#[derive(Clone, Copy, Debug)]
pub struct ExpertWeightsReport {
    /// Expert tensors built from weight files.
    pub replaced: usize,
    /// Expert tensors copied unchanged from shard 0 (no files were given for them).
    pub copied: usize,
    /// Bytes of the whole bank as served.
    pub bytes: u64,
    /// Relative L2 error added by re-quantising a sum of stages to Q8_0; 0 when nothing was summed.
    pub requantisation_error: f64,
}

/// Tensor type, private to this engine, of an expert matrix in trellis rows (`trellis_rows`): 256 weights a block,
/// `TRELLIS_BLOCK_BYTES` bytes. No GGUF type has this number.
pub const TRELLIS_EXPERT_KIND: u32 = 200;

/// The form the routed experts of weight files are served in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServedExpertForm {
    /// GGML Q8_0, from any stage files, summed.
    Q8,
    /// The trellis codes themselves; every tensor has exactly one trellis stage.
    Trellis,
}

impl ServedExpertForm {
    /// The tensor type of an expert matrix in this form.
    pub const fn kind(self) -> u32 {
        match self {
            Self::Q8 => 8,
            Self::Trellis => TRELLIS_EXPERT_KIND,
        }
    }
}

impl Qwen4ExpArtifact {
    /// Builds the expert bank from `files` in `form` and serves every routed expert from it from now on. Must run
    /// before the expert bank is loaded or any expert descriptor is handed out.
    pub fn attach_expert_weights(
        &mut self,
        files: &[ExpertTensorFiles],
        form: ServedExpertForm,
    ) -> Result<ExpertWeightsReport, BindingError> {
        if self.expert_override.is_some() || self.resident_experts.is_some() {
            return Err(BindingError::Role("expert_weights_already_bound"));
        }
        let (image, report, entries) = expert_image::build(self, files, form)?;
        for (role, tensor) in entries {
            self.roles.insert(role, tensor);
        }
        self.expert_override = Some(image);
        self.expert_form = Some(form);
        Ok(report)
    }

    /// The form the routed experts are served in when they come from weight files instead of shard 0.
    pub fn served_expert_form(&self) -> Option<ServedExpertForm> {
        self.expert_form
    }

    /// The roles of the routed expert tensors, layer by layer.
    fn routed_expert_roles(&self) -> Result<Vec<TensorRole>, BindingError> {
        let topology = &self.topology;
        let layers =
            compiled_shapes::expert_layers(topology.block_count, topology.expert_count, topology.embedding_length)
                .ok_or(BindingError::Geometry("expert_weights_layers"))?;
        let roles = [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts];
        Ok((0..layers).flat_map(|layer| roles.map(|role| TensorRole::Layer { layer, role })).collect())
    }

    /// The file every routed-expert tensor is read from: the attached bank, or shard 0.
    pub(super) fn expert_file(&self) -> &VerifiedGgufFile {
        self.expert_override.as_ref().unwrap_or(&self.shards[0])
    }

    pub(super) fn expert_file_mut(&mut self) -> &mut VerifiedGgufFile {
        self.expert_override.as_mut().unwrap_or(&mut self.shards[0])
    }
}

/// The file the tensor of `role` (resolved in `shard`) is read from. Takes the artifact's two file fields so the
/// caller may keep a borrow of its tensor directory.
pub(super) fn file_of_mut<'a>(
    shards: &'a mut [VerifiedGgufFile; 2],
    bank: &'a mut Option<VerifiedGgufFile>,
    role: TensorRole,
    shard: u8,
) -> &'a mut VerifiedGgufFile {
    let routed = matches!(
        role,
        TensorRole::Layer { role: LayerRole::FfnGateExperts | LayerRole::FfnUpExperts | LayerRole::FfnDownExperts, .. }
    );
    match bank {
        Some(bank) if routed => bank,
        _ => &mut shards[usize::from(shard)],
    }
}
