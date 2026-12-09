//! Finite GR weight access from the retained verified artifact.
use super::{
    BindingIdentity, GlobalRole, InputBindingError, InputResult, LayerRole, ModelBinding, TensorRole, TensorSignature,
};
use super::part_rows::stream_part_rows;
use leleka_cuda_driver::Dims;

mod q8_0_rows;
mod source_roles;
use source_roles::{layer_source_roles, shared_layer_roles};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GrRole {
    Attention(u32),
    Ffn(u32),
    Final,
}

pub(crate) struct GrWeights {
    binding: BindingIdentity,
    role: GrRole,
    norm: Box<[f32]>,
    down: Box<[u16]>,
    up: Box<[u16]>,
    inject: Option<Box<[u16]>>,
    epsilon: f32,
}
impl GrWeights {
    pub(crate) fn matches(&self, binding: &BindingIdentity, role: GrRole) -> bool {
        self.binding.matches(binding) && self.role == role
    }
    pub(crate) fn norm(&self) -> &[f32] {
        &self.norm
    }
    pub(crate) fn down(&self) -> &[u16] {
        &self.down
    }
    pub(crate) fn up(&self) -> &[u16] {
        &self.up
    }
    pub(crate) fn inject(&self) -> Option<&[u16]> {
        self.inject.as_deref()
    }
    pub(crate) fn epsilon(&self) -> f32 {
        self.epsilon
    }
}

/// Admit the whole set before allocation or the first row read, then the metadata epsilon.
fn admit_role_set(artifact: &mut super::Qwen4ExpArtifact, roles: &[Option<HcTensor>; 4]) -> InputResult<()> {
    for t in roles.iter().flatten() {
        let tensor = artifact.tensor(t.role).map_err(|_| InputBindingError::Geometry)?;
        validate_descriptor(TensorSignature::of(tensor), t.columns, t.tensor_rows, t.norm)?;
    }
    let metadata_epsilon = artifact.topology().rms_epsilon();
    if !metadata_epsilon.is_finite() || metadata_epsilon < 0.0 {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}
/// The finite F32 norm row.
fn read_norm(artifact: &mut super::Qwen4ExpArtifact, tensor: HcTensor) -> InputResult<Box<[f32]>> {
    let norm_bytes = read_row(artifact, tensor.role, 0, tensor.columns * 4)?;
    let mut norm = Vec::new();
    norm.try_reserve_exact(tensor.columns).map_err(|_| InputBindingError::Allocation)?;
    for chunk in norm_bytes.as_chunks::<4>().0 {
        let value = f32::from_bits(u32::from_le_bytes(*chunk));
        if !value.is_finite() {
            return Err(InputBindingError::NonFinite);
        }
        norm.push(value);
    }
    drop(norm_bytes);
    Ok(norm.into_boxed_slice())
}

type GrTensors = (Box<[f32]>, Box<[u16]>, Box<[u16]>, Option<Box<[u16]>>);

/// The norm row, then the down, up and optional inject matrices, read in this order.
fn read_gr_tensors(
    artifact: &mut super::Qwen4ExpArtifact,
    roles: &[Option<HcTensor>; 4],
) -> InputResult<GrTensors> {
    let norm = read_norm(artifact, roles[0].ok_or(InputBindingError::Geometry)?)?;
    let down = read_bf16(artifact, roles[1].ok_or(InputBindingError::Geometry)?)?;
    let up = read_bf16(artifact, roles[2].ok_or(InputBindingError::Geometry)?)?;
    let inject = roles[3].map(|descriptor| read_bf16(artifact, descriptor)).transpose()?;
    Ok((norm, down, up, inject))
}

impl ModelBinding {
    /// The tensors of one hyper-connection read as this file holds them.
    fn hc_role_set(&self, role: GrRole) -> InputResult<[Option<HcTensor>; 4]> {
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        let fused = artifact.tensor(TensorRole::Layer { layer: 0, role: LayerRole::HcAttnDownInject }).is_ok();
        role_set(role, HcFile { layers: self.layer_count(), dims: self.dims(), fused })
    }
    pub(crate) fn gr_weights(&self, role: GrRole) -> InputResult<GrWeights> {
        let roles = self.hc_role_set(role)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| InputBindingError::Busy)?;
        admit_role_set(&mut artifact, &roles)?;
        let (norm, down, up, inject) = read_gr_tensors(&mut artifact, &roles)?;
        Ok(GrWeights {
            binding: self.identity(),
            role,
            norm,
            down,
            up,
            inject,
            // Original core/layer.cpp46 and both gr_read sites use RMS_EPS.
            epsilon: 1.0e-6_f32,
        })
    }
}

impl ModelBinding {
    pub(crate) fn gr_source_bytes(&self, role: GrRole) -> InputResult<[usize; 4]> {
        let roles = self.hc_role_set(role)?;
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        let mut bytes = [0; 4];
        for (i, part) in roles.into_iter().enumerate() {
            if let Some(part) = part {
                bytes[i] = part_bytes(&artifact, part)?;
            }
        }
        Ok(bytes)
    }
    pub(crate) fn validate_dense_sources(&self) -> InputResult<()> {
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| InputBindingError::Busy)?;
        // Descriptors remain immutable inside this binding. Check each retained
        // source once rather than stat the same shard for every matrix.
        let mut checked = [false; 2];
        let fused = artifact.tensor(TensorRole::Layer { layer: 0, role: LayerRole::HcAttnDownInject }).is_ok();
        let mut validate = |role| validate_source_once(&mut artifact, &mut checked, role);
        for layer in self.ordered_layers() {
            let l = u8::try_from(layer.index()).map_err(|_| InputBindingError::Range)?;
            for &role in layer_source_roles(layer.kind(), fused).iter().chain(shared_layer_roles(fused)) {
                validate(TensorRole::Layer { layer: l, role })?;
            }
        }
        for role in [GlobalRole::OutputHcNorm, GlobalRole::OutputHcDown, GlobalRole::OutputHcUp] {
            validate(TensorRole::Global(role))?;
        }
        Ok(())
    }
}

/// The size of one part: its share of the tensor that holds it.
fn part_bytes(artifact: &super::Qwen4ExpArtifact, part: HcTensor) -> InputResult<usize> {
    let tensor = artifact.tensor(part.role).map_err(|_| InputBindingError::Geometry)?;
    let bytes = usize::try_from(tensor.byte_length()).map_err(|_| InputBindingError::Geometry)?;
    Ok(bytes / part.tensor_rows * part.rows)
}

/// Validate the shard behind `role` unless an earlier role already validated it.
fn validate_source_once(
    artifact: &mut super::Qwen4ExpArtifact,
    checked: &mut [bool; 2],
    role: TensorRole,
) -> InputResult<()> {
    let shard = usize::from(artifact.tensor(role).map_err(|_| InputBindingError::Geometry)?.shard());
    let done = checked.get_mut(shard).ok_or(InputBindingError::Geometry)?;
    if !*done {
        artifact.validate_tensor_source(role).map_err(|_| InputBindingError::Read)?;
        *done = true;
    }
    Ok(())
}

/// One matrix or vector of a hyper-connection read: `rows` rows from row `first` of a tensor of `tensor_rows`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HcTensor {
    role: TensorRole,
    columns: usize,
    rows: usize,
    norm: bool,
    first: usize,
    tensor_rows: usize,
}
impl HcTensor {
    /// A whole tensor of `rows` rows.
    fn whole(role: TensorRole, columns: usize, rows: usize) -> Self {
        Self { role, columns, rows, norm: false, first: 0, tensor_rows: rows }
    }
}
/// What of the bound file decides where its hyper-connection tensors are.
#[derive(Clone, Copy)]
struct HcFile {
    layers: u32,
    dims: Dims,
    /// Down and inject share one tensor: the down rows first, then the inject rows.
    fused: bool,
}
/// The norm, down, up and (for a layer) inject tensors of a GR role.
fn hc_tensors(role: GrRole, layer_count: u32) -> InputResult<(TensorRole, TensorRole, TensorRole, Option<TensorRole>)> {
    match role {
        GrRole::Final => Ok((
            TensorRole::Global(GlobalRole::OutputHcNorm),
            TensorRole::Global(GlobalRole::OutputHcDown),
            TensorRole::Global(GlobalRole::OutputHcUp),
            None,
        )),
        GrRole::Attention(layer) | GrRole::Ffn(layer) => {
            if layer >= layer_count {
                return Err(InputBindingError::Range);
            }
            let attention = matches!(role, GrRole::Attention(_));
            let layer = u8::try_from(layer).map_err(|_| InputBindingError::Range)?;
            let variants = if attention {
                [LayerRole::HcAttnNorm, LayerRole::HcAttnDown, LayerRole::HcAttnUp, LayerRole::HcAttnInject]
            } else {
                [LayerRole::HcFfnNorm, LayerRole::HcFfnDown, LayerRole::HcFfnUp, LayerRole::HcFfnInject]
            };
            Ok((
                TensorRole::Layer { layer, role: variants[0] },
                TensorRole::Layer { layer, role: variants[1] },
                TensorRole::Layer { layer, role: variants[2] },
                Some(TensorRole::Layer { layer, role: variants[3] }),
            ))
        }
    }
}
fn role_set(role: GrRole, file: HcFile) -> InputResult<[Option<HcTensor>; 4]> {
    let (norm, down, up, inject) = hc_tensors(role, file.layers)?;
    let (width, hidden, streams) = (file.dims.hc_width(), file.dims.hc_lr, file.dims.hc);
    let norm = HcTensor { norm: true, ..HcTensor::whole(norm, width, 1) };
    let up = HcTensor::whole(up, hidden, width);
    let mut down = HcTensor::whole(down, width, hidden);
    let mut inject = inject.map(|role| HcTensor::whole(role, width, streams));
    if let Some(part) = inject.as_mut().filter(|_| file.fused) {
        down = HcTensor { role: fused_down_role(down.role)?, tensor_rows: hidden + streams, ..down };
        *part = HcTensor { role: down.role, first: hidden, tensor_rows: hidden + streams, ..*part };
    }
    Ok([Some(norm), Some(down), Some(up), inject])
}
/// The fused tensor that stands where a separate down matrix would.
fn fused_down_role(down: TensorRole) -> InputResult<TensorRole> {
    match down {
        TensorRole::Layer { layer, role: LayerRole::HcAttnDown } => {
            Ok(TensorRole::Layer { layer, role: LayerRole::HcAttnDownInject })
        }
        TensorRole::Layer { layer, role: LayerRole::HcFfnDown } => {
            Ok(TensorRole::Layer { layer, role: LayerRole::HcFfnDownInject })
        }
        _ => Err(InputBindingError::Geometry),
    }
}

fn validate_descriptor(tensor: TensorSignature<'_>, columns: usize, rows: usize, norm: bool) -> InputResult<()> {
    let TensorSignature { kind, shape, bytes } = tensor;
    if (norm && kind != 0) || (!norm && ![0, 8, 30].contains(&kind)) {
        return Err(InputBindingError::UnsupportedKind);
    }
    let expected_shape = if norm { vec![columns as u64] } else { vec![columns as u64, rows as u64] };
    let expected_bytes = super::decode::row_bytes(kind, columns)?.checked_mul(rows).ok_or(InputBindingError::Geometry)?;
    if shape != expected_shape || bytes != expected_bytes as u64 {
        return Err(InputBindingError::Geometry);
    }
    Ok(())
}
fn exact_bf16(bits: u32) -> InputResult<u16> {
    if !f32::from_bits(bits).is_finite() {
        return Err(InputBindingError::NonFinite);
    }
    if bits & 0xffff != 0 {
        return Err(InputBindingError::UnsupportedKind);
    }
    Ok((bits >> 16) as u16)
}
/// The full rows of one part as exactly `limit` bytes.
fn read_rows_exact(artifact: &mut super::Qwen4ExpArtifact, part: HcTensor, limit: usize) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| InputBindingError::Allocation)?;
    stream_part_rows(artifact, part.role, (part.first, part.rows), part.tensor_rows, |chunk| {
        if bytes.len().checked_add(chunk.len()).is_none_or(|n| n > limit) {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        bytes.extend_from_slice(chunk);
        Ok(())
    })
    .map_err(|_| InputBindingError::Read)?;
    if bytes.len() != limit {
        return Err(InputBindingError::Read);
    }
    Ok(bytes)
}
/// Append one row as BF16 words: F32 rows must narrow exactly, BF16 rows must be finite.
fn push_bf16_row(values: &mut Vec<u16>, row: &[u8], kind: u32) -> InputResult<()> {
    if kind == 8 {
        return q8_0_rows::push_dequantised_row(values, row);
    }
    if kind == 0 {
        for chunk in row.as_chunks::<4>().0 {
            values.push(exact_bf16(u32::from_le_bytes(*chunk))?);
        }
    } else {
        for chunk in row.as_chunks::<2>().0 {
            let word = u16::from_le_bytes(*chunk);
            if !f32::from_bits(u32::from(word) << 16).is_finite() {
                return Err(InputBindingError::NonFinite);
            }
            values.push(word);
        }
    }
    Ok(())
}
fn read_bf16(artifact: &mut super::Qwen4ExpArtifact, part: HcTensor) -> InputResult<Box<[u16]>> {
    let (columns, rows) = (part.columns, part.rows);
    let kind = artifact.tensor(part.role).map_err(|_| InputBindingError::Geometry)?.kind();
    let row_bytes = super::decode::row_bytes(kind, columns)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(columns.checked_mul(rows).ok_or(InputBindingError::Geometry)?)
        .map_err(|_| InputBindingError::Allocation)?;
    let limit = row_bytes.checked_mul(rows).ok_or(InputBindingError::Geometry)?;
    let bytes = read_rows_exact(artifact, part, limit)?;
    for row in bytes.chunks_exact(row_bytes) {
        push_bf16_row(&mut values, row, kind)?;
    }
    Ok(values.into_boxed_slice())
}

fn read_row(artifact: &mut super::Qwen4ExpArtifact, role: TensorRole, row: u64, limit: usize) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| InputBindingError::Allocation)?;
    artifact
        .stream_row(role, row, |chunk| {
            if bytes.len().checked_add(chunk.len()).is_none_or(|end| end > limit) {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            bytes.extend_from_slice(chunk);
            Ok(())
        })
        .map_err(|_| InputBindingError::Read)?;
    if bytes.len() != limit {
        return Err(InputBindingError::Read);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests;
