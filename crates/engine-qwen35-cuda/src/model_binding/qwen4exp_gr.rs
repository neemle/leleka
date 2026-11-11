//! Finite GR weight access from the retained verified artifact.
use super::{
    BindingIdentity, GlobalRole, InputBindingError, InputResult, LayerRole, ModelBinding, TensorRole, TensorSignature,
};

const WIDTH: usize = 4 * 2560;
const HIDDEN: usize = 320;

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
fn admit_role_set(artifact: &mut super::Qwen4ExpArtifact, roles: &[Option<RoleDescriptor>; 4]) -> InputResult<()> {
    for (tensor_role, columns, rows, norm) in roles.iter().flatten().copied() {
        let tensor = artifact.tensor(tensor_role).map_err(|_| InputBindingError::Geometry)?;
        validate_descriptor(TensorSignature::of(tensor), columns, rows, norm)?;
    }
    let metadata_epsilon = artifact.topology().rms_epsilon();
    if !metadata_epsilon.is_finite() || metadata_epsilon < 0.0 {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}
/// The finite F32 norm row.
fn read_norm(artifact: &mut super::Qwen4ExpArtifact, norm_role: TensorRole) -> InputResult<Box<[f32]>> {
    let norm_bytes = read_row(artifact, norm_role, 0, WIDTH * 4)?;
    let mut norm = Vec::new();
    norm.try_reserve_exact(WIDTH).map_err(|_| InputBindingError::Allocation)?;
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
    roles: &[Option<RoleDescriptor>; 4],
) -> InputResult<GrTensors> {
    let norm = read_norm(artifact, roles[0].ok_or(InputBindingError::Geometry)?.0)?;
    let down = read_bf16(artifact, roles[1].ok_or(InputBindingError::Geometry)?)?;
    let up = read_bf16(artifact, roles[2].ok_or(InputBindingError::Geometry)?)?;
    let inject = roles[3].map(|descriptor| read_bf16(artifact, descriptor)).transpose()?;
    Ok((norm, down, up, inject))
}

impl ModelBinding {
    pub(crate) fn gr_weights(&self, role: GrRole) -> InputResult<GrWeights> {
        let roles = role_set(role, self.layer_count())?;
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
        let roles = role_set(role, self.layer_count())?;
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        let mut bytes = [0; 4];
        for (i, role) in roles.into_iter().enumerate() {
            if let Some((role, _, _, _)) = role {
                bytes[i] =
                    usize::try_from(artifact.tensor(role).map_err(|_| InputBindingError::Geometry)?.byte_length())
                        .map_err(|_| InputBindingError::Geometry)?;
            }
        }
        Ok(bytes)
    }
    pub(crate) fn validate_dense_sources(&self) -> InputResult<()> {
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| InputBindingError::Busy)?;
        // Descriptors remain immutable inside this binding. Check each retained
        // source once rather than stat the same shard for every matrix.
        let mut checked = [false; 2];
        let mut validate = |role| validate_source_once(&mut artifact, &mut checked, role);
        for layer in self.ordered_layers() {
            let l = u8::try_from(layer.index()).map_err(|_| InputBindingError::Range)?;
            for role in layer_source_roles(layer.kind()).iter().copied().chain(SHARED_LAYER_ROLES) {
                validate(TensorRole::Layer { layer: l, role })?;
            }
        }
        for role in [GlobalRole::OutputHcNorm, GlobalRole::OutputHcDown, GlobalRole::OutputHcUp] {
            validate(TensorRole::Global(role))?;
        }
        Ok(())
    }
}

/// The roles every layer has regardless of its kind.
const SHARED_LAYER_ROLES: [LayerRole; 9] = [
    LayerRole::FfnGateInp,
    LayerRole::HcAttnNorm,
    LayerRole::HcAttnDown,
    LayerRole::HcAttnUp,
    LayerRole::HcAttnInject,
    LayerRole::HcFfnNorm,
    LayerRole::HcFfnDown,
    LayerRole::HcFfnUp,
    LayerRole::HcFfnInject,
];

/// The roles specific to the layer kind.
fn layer_source_roles(kind: super::BoundLayerKind) -> &'static [LayerRole] {
    match kind {
        super::BoundLayerKind::Gdn => &[
            LayerRole::AttnQkv,
            LayerRole::AttnGate,
            LayerRole::SsmAlpha,
            LayerRole::SsmBeta,
            LayerRole::SsmOut,
            LayerRole::SsmConv1d,
            LayerRole::SsmA,
            LayerRole::SsmDtBias,
            LayerRole::SsmNorm,
        ],
        super::BoundLayerKind::Qsa => &[
            LayerRole::AttnQ,
            LayerRole::AttnK,
            LayerRole::AttnV,
            LayerRole::AttnOutput,
            LayerRole::IndexerQProj,
            LayerRole::IndexerKProj,
            LayerRole::AttnQNorm,
            LayerRole::AttnKNorm,
            LayerRole::IndexerQNorm,
            LayerRole::IndexerKNorm,
        ],
    }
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

type RoleDescriptor = (TensorRole, usize, usize, bool);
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
fn role_set(role: GrRole, layer_count: u32) -> InputResult<[Option<RoleDescriptor>; 4]> {
    let (norm, down, up, inject) = hc_tensors(role, layer_count)?;
    Ok([
        Some((norm, WIDTH, 1, true)),
        Some((down, WIDTH, HIDDEN, false)),
        Some((up, HIDDEN, WIDTH, false)),
        inject.map(|role| (role, WIDTH, 4, false)),
    ])
}

fn validate_descriptor(tensor: TensorSignature<'_>, columns: usize, rows: usize, norm: bool) -> InputResult<()> {
    let TensorSignature { kind, shape, bytes } = tensor;
    if (norm && kind != 0) || (!norm && ![0, 30].contains(&kind)) {
        return Err(InputBindingError::UnsupportedKind);
    }
    let expected_shape = if norm { vec![columns as u64] } else { vec![columns as u64, rows as u64] };
    let expected_bytes = columns
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(if kind == 30 { 2 } else { 4 }))
        .ok_or(InputBindingError::Geometry)?;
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
/// `rows` full rows of a tensor as exactly `limit` bytes.
fn read_rows_exact(
    artifact: &mut super::Qwen4ExpArtifact,
    role: TensorRole,
    rows: usize,
    limit: usize,
) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| InputBindingError::Allocation)?;
    artifact
        .stream_rows(role, 0, rows as u64, |chunk| {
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
fn read_bf16(artifact: &mut super::Qwen4ExpArtifact, descriptor: RoleDescriptor) -> InputResult<Box<[u16]>> {
    let (role, columns, rows, _) = descriptor;
    let kind = artifact.tensor(role).map_err(|_| InputBindingError::Geometry)?.kind();
    let row_bytes = columns.checked_mul(if kind == 30 { 2 } else { 4 }).ok_or(InputBindingError::Geometry)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(columns.checked_mul(rows).ok_or(InputBindingError::Geometry)?)
        .map_err(|_| InputBindingError::Allocation)?;
    let limit = row_bytes.checked_mul(rows).ok_or(InputBindingError::Geometry)?;
    let bytes = read_rows_exact(artifact, role, rows, limit)?;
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
#[path = "qwen4exp_gr/tests.rs"]
mod tests;
