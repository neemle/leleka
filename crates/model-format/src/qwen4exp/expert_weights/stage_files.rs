//! The routed tensors with the weight files that replace them, and the checks a file passes before it is read.

use super::q8_expert::BLOCK_WEIGHTS;
use super::{ExpertStageFile, ExpertTensorFiles, refuse};
use crate::qwen4exp::{BindingError, Qwen4ExpArtifact, ResolvedTensor, TensorRole};
use std::fs::File;

/// Every routed-expert tensor of the trunk, layer by layer, with the files that replace it.
pub(super) type Covered<'f> = Vec<(TensorRole, Option<&'f ExpertTensorFiles>)>;

/// The experts of one tensor and the blocks of 256 weights of one expert.
#[derive(Clone, Copy, Debug)]
pub(super) struct BankShape {
    pub(super) experts: usize,
    pub(super) blocks: usize,
    pub(super) blocks_per_row: usize,
}

/// A layer is covered as a whole or not at all, and every file names a routed tensor of the model.
pub(super) fn covered<'f>(
    artifact: &Qwen4ExpArtifact,
    files: &'f [ExpertTensorFiles],
) -> Result<Covered<'f>, BindingError> {
    let roles = artifact.routed_expert_roles()?;
    let mut covered = Vec::with_capacity(roles.len());
    for layer in roles.as_chunks::<3>().0 {
        covered.extend(layer_cover(files, layer)?);
    }
    let used = covered.iter().filter(|(_, given)| given.is_some()).count();
    if used != files.len() || used == 0 {
        return Err(refuse("expert weight files name a tensor the model has no routed bank for, or none at all"));
    }
    Ok(covered)
}

fn layer_cover<'f>(files: &'f [ExpertTensorFiles], roles: &[TensorRole]) -> Result<Covered<'f>, BindingError> {
    let layer = roles.iter().map(|&role| Ok((role, find(files, role)?))).collect::<Result<Covered, BindingError>>()?;
    let given = layer.iter().filter(|(_, given)| given.is_some()).count();
    if given != 0 && given != roles.len() {
        return Err(refuse("expert weight files must cover gate, up and down of a layer together"));
    }
    Ok(layer)
}

fn find(files: &[ExpertTensorFiles], role: TensorRole) -> Result<Option<&ExpertTensorFiles>, BindingError> {
    let mut found = files.iter().filter(|f| role == TensorRole::Layer { layer: f.layer, role: f.role });
    let first = found.next();
    if found.next().is_some() {
        return Err(refuse("expert weight files name one tensor twice"));
    }
    Ok(first)
}

/// The shape of the model's expert bank `tensor`, once the files of `given` declare the same matrix.
pub(super) fn bank_shape(tensor: &ResolvedTensor, given: &ExpertTensorFiles) -> Result<BankShape, BindingError> {
    let &[columns, rows, experts] = tensor.dimensions.as_slice() else {
        return Err(BindingError::Geometry("expert_weights_dimensions"));
    };
    if columns % BLOCK_WEIGHTS as u64 != 0 || given.stages.is_empty() {
        return Err(BindingError::Geometry("expert_weights_block"));
    }
    if (given.rows, given.columns) != (rows, columns) {
        return Err(refuse(format!(
            "{}: the files declare experts of {} x {}, the model has {rows} x {columns}",
            tensor.name, given.rows, given.columns
        )));
    }
    let count = |value: u64| usize::try_from(value).map_err(|_| BindingError::Geometry("expert_weights_dimensions"));
    let blocks_per_row = columns / BLOCK_WEIGHTS as u64;
    let blocks = count(rows * blocks_per_row)?;
    Ok(BankShape { experts: count(experts)?, blocks, blocks_per_row: count(blocks_per_row)? })
}

/// A stage file holds exactly the experts of its tensor.
pub(super) fn open_stage(stage: &ExpertStageFile, shape: BankShape) -> Result<File, BindingError> {
    let named = |error: std::io::Error| refuse(format!("{}: {error}", stage.path.display()));
    let file = File::open(&stage.path).map_err(named)?;
    let length = file.metadata().map_err(named)?.len();
    let wanted = (shape.experts * stage.codec.expert_bytes(shape.blocks)) as u64;
    if length != wanted {
        return Err(refuse(format!("{}: {length} bytes, expected {wanted}", stage.path.display())));
    }
    Ok(file)
}
