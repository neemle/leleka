//! The trellis form of the expert bank: a routed-expert tensor that has a weight file IS that file. A stage file holds
//! its experts in index order, each as its code plane followed by its scale plane, which is what the kernels read, so
//! nothing is converted or copied: the file is read and mapped as the tensor, from memory or from disk.

use super::stage_files::{self, BankShape};
use super::{ExpertStageCodec, ExpertTensorFiles, ExpertWeightsReport, TRELLIS_EXPERT_KIND, refuse};
use crate::gguf::ExternalTensor;
use crate::qwen4exp::{BindingError, Qwen4ExpArtifact, ResolvedTensor, TensorRole, VerifiedGgufFile};
use sha2::{Digest, Sha256};

/// Tensors replaced by their files so far, and the bytes of those served from shard 0 as they are.
struct MappedBank {
    replaced: Vec<(TensorRole, ResolvedTensor)>,
    files: Vec<ExternalTensor>,
    kept: usize,
    bytes: u64,
    identity: Sha256,
}

type Bound = (VerifiedGgufFile, ExpertWeightsReport, Vec<(TensorRole, ResolvedTensor)>);

pub(super) fn bind(artifact: &Qwen4ExpArtifact, files: &[ExpertTensorFiles]) -> Result<Bound, BindingError> {
    let mut bank = MappedBank { replaced: Vec::new(), files: Vec::new(), kept: 0, bytes: 0, identity: Sha256::new() };
    bank.identity.update(artifact.shards[0].artifact_sha256());
    for (role, given) in stage_files::covered(artifact, files)? {
        let tensor = artifact.tensor(role)?;
        match given {
            Some(given) => bank.replace(role, tensor, given)?,
            None => bank.keep(tensor),
        }
    }
    bank.publish(&artifact.shards[0])
}

impl MappedBank {
    fn keep(&mut self, tensor: &ResolvedTensor) {
        self.kept += 1;
        self.bytes += tensor.byte_length;
    }

    fn replace(
        &mut self,
        role: TensorRole,
        tensor: &ResolvedTensor,
        given: &ExpertTensorFiles,
    ) -> Result<(), BindingError> {
        let shape = stage_files::bank_shape(tensor, given)?;
        let (file, length) = trellis_stage(given, shape)?;
        self.identity.update(tensor.name.as_bytes());
        self.identity.update(length.to_le_bytes());
        self.bytes += length;
        self.files.push(ExternalTensor { tensor_number: tensor.tensor_number, kind: TRELLIS_EXPERT_KIND, file });
        self.replaced.push((role, file_tensor(tensor, length)));
        Ok(())
    }

    fn publish(self, shard: &VerifiedGgufFile) -> Result<Bound, BindingError> {
        let report = ExpertWeightsReport {
            replaced: self.replaced.len(),
            copied: self.kept,
            bytes: self.bytes,
            anonymous_bytes: 0,
            requantisation_error: 0.0,
        };
        let identity: [u8; 32] = self.identity.finalize().into();
        let file = shard.with_external_tensors(self.files, identity).map_err(BindingError::Io)?;
        Ok((file, report, self.replaced))
    }
}

/// The one stage file of `given` and its length. There is no sum of stages here, and the kernels need rows of an even
/// number of blocks.
fn trellis_stage(given: &ExpertTensorFiles, shape: BankShape) -> Result<(std::fs::File, u64), BindingError> {
    let [stage] = given.stages.as_slice() else {
        return Err(refuse("the trellis form serves one stage a tensor"));
    };
    if stage.codec != ExpertStageCodec::Trellis || !shape.blocks_per_row.is_multiple_of(2) {
        return Err(refuse("the trellis form needs a trellis stage and an even number of blocks a row"));
    }
    let file = stage_files::open_stage(stage, shape)?;
    Ok((file, (shape.experts * stage.codec.expert_bytes(shape.blocks)) as u64))
}

/// The tensor as its own file holds it: from the first byte to the last.
fn file_tensor(tensor: &ResolvedTensor, length: u64) -> ResolvedTensor {
    ResolvedTensor {
        shard: 0,
        tensor_number: tensor.tensor_number,
        name: tensor.name.clone(),
        kind: TRELLIS_EXPERT_KIND,
        dimensions: tensor.dimensions.clone(),
        absolute_start: 0,
        byte_length: length,
        file_size: length,
    }
}
