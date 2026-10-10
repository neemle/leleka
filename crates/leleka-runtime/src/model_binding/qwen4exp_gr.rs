//! Finite GR weight access from the retained verified artifact.
use super::{
    BindingIdentity, GlobalRole, InputBindingError, InputResult, LayerRole, ModelBinding,
    TensorRole,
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

impl ModelBinding {
    pub(crate) fn gr_weights(&self, role: GrRole) -> InputResult<GrWeights> {
        let roles = role_set(role, self.layer_count())?;
        let mut artifact = self
            .artifact
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?;
        // Admit the whole set before allocation or the first row read.
        for (tensor_role, columns, rows, norm) in roles.iter().flatten().copied() {
            let tensor = artifact
                .tensor(tensor_role)
                .map_err(|_| InputBindingError::Geometry)?;
            validate_descriptor(
                tensor.kind(),
                tensor.dimensions(),
                tensor.byte_length(),
                columns,
                rows,
                norm,
            )?;
        }
        let metadata_epsilon = artifact.topology().rms_epsilon();
        if !metadata_epsilon.is_finite() || metadata_epsilon < 0.0 {
            return Err(InputBindingError::Metadata);
        }
        let norm_role = roles[0].ok_or(InputBindingError::Geometry)?.0;
        let norm_bytes = read_row(&mut artifact, norm_role, 0, WIDTH * 4)?;
        let mut norm = Vec::new();
        norm.try_reserve_exact(WIDTH)
            .map_err(|_| InputBindingError::Allocation)?;
        for chunk in norm_bytes.as_chunks::<4>().0 {
            let value = f32::from_bits(u32::from_le_bytes(*chunk));
            if !value.is_finite() {
                return Err(InputBindingError::NonFinite);
            }
            norm.push(value);
        }
        drop(norm_bytes);
        let down = read_bf16(&mut artifact, roles[1].ok_or(InputBindingError::Geometry)?)?;
        let up = read_bf16(&mut artifact, roles[2].ok_or(InputBindingError::Geometry)?)?;
        let inject = if roles[3].is_some() {
            Some(read_bf16(
                &mut artifact,
                roles[3].ok_or(InputBindingError::Geometry)?,
            )?)
        } else {
            None
        };
        Ok(GrWeights {
            binding: self.identity(),
            role,
            norm: norm.into_boxed_slice(),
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
        let artifact = self
            .artifact
            .try_borrow()
            .map_err(|_| InputBindingError::Busy)?;
        let mut bytes = [0; 4];
        for (i, role) in roles.into_iter().enumerate() {
            if let Some((role, _, _, _)) = role {
                bytes[i] = usize::try_from(
                    artifact
                        .tensor(role)
                        .map_err(|_| InputBindingError::Geometry)?
                        .byte_length(),
                )
                .map_err(|_| InputBindingError::Geometry)?;
            }
        }
        Ok(bytes)
    }
    pub(crate) fn validate_dense_sources(&self) -> InputResult<()> {
        let mut artifact = self
            .artifact
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?;
        // Descriptors remain immutable inside this binding. Check each retained
        // source once rather than stat the same shard for every matrix.
        let mut checked = [false; 2];
        let mut validate = |role| -> InputResult<()> {
            let shard = usize::from(
                artifact
                    .tensor(role)
                    .map_err(|_| InputBindingError::Geometry)?
                    .shard(),
            );
            let done = checked.get_mut(shard).ok_or(InputBindingError::Geometry)?;
            if !*done {
                artifact
                    .validate_tensor_source(role)
                    .map_err(|_| InputBindingError::Read)?;
                *done = true;
            }
            Ok(())
        };
        for layer in self.ordered_layers() {
            let l = u8::try_from(layer.index()).map_err(|_| InputBindingError::Range)?;
            let roles: &[LayerRole] = match layer.kind() {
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
            };
            for role in roles.iter().copied().chain([
                LayerRole::FfnGateInp,
                LayerRole::HcAttnNorm,
                LayerRole::HcAttnDown,
                LayerRole::HcAttnUp,
                LayerRole::HcAttnInject,
                LayerRole::HcFfnNorm,
                LayerRole::HcFfnDown,
                LayerRole::HcFfnUp,
                LayerRole::HcFfnInject,
            ]) {
                validate(TensorRole::Layer { layer: l, role })?;
            }
        }
        for role in [
            GlobalRole::OutputHcNorm,
            GlobalRole::OutputHcDown,
            GlobalRole::OutputHcUp,
        ] {
            validate(TensorRole::Global(role))?;
        }
        Ok(())
    }
}

type RoleDescriptor = (TensorRole, usize, usize, bool);
fn role_set(role: GrRole, layer_count: u32) -> InputResult<[Option<RoleDescriptor>; 4]> {
    let (norm, down, up, inject) = match role {
        GrRole::Final => (
            TensorRole::Global(GlobalRole::OutputHcNorm),
            TensorRole::Global(GlobalRole::OutputHcDown),
            TensorRole::Global(GlobalRole::OutputHcUp),
            None,
        ),
        GrRole::Attention(layer) | GrRole::Ffn(layer) => {
            if layer >= layer_count {
                return Err(InputBindingError::Range);
            }
            let attention = matches!(role, GrRole::Attention(_));
            let layer = u8::try_from(layer).map_err(|_| InputBindingError::Range)?;
            let variants = if attention {
                [
                    LayerRole::HcAttnNorm,
                    LayerRole::HcAttnDown,
                    LayerRole::HcAttnUp,
                    LayerRole::HcAttnInject,
                ]
            } else {
                [
                    LayerRole::HcFfnNorm,
                    LayerRole::HcFfnDown,
                    LayerRole::HcFfnUp,
                    LayerRole::HcFfnInject,
                ]
            };
            (
                TensorRole::Layer {
                    layer,
                    role: variants[0],
                },
                TensorRole::Layer {
                    layer,
                    role: variants[1],
                },
                TensorRole::Layer {
                    layer,
                    role: variants[2],
                },
                Some(TensorRole::Layer {
                    layer,
                    role: variants[3],
                }),
            )
        }
    };
    Ok([
        Some((norm, WIDTH, 1, true)),
        Some((down, WIDTH, HIDDEN, false)),
        Some((up, HIDDEN, WIDTH, false)),
        inject.map(|role| (role, WIDTH, 4, false)),
    ])
}

fn validate_descriptor(
    kind: u32,
    shape: &[u64],
    bytes: u64,
    columns: usize,
    rows: usize,
    norm: bool,
) -> InputResult<()> {
    if (norm && kind != 0) || (!norm && ![0, 30].contains(&kind)) {
        return Err(InputBindingError::UnsupportedKind);
    }
    let expected_shape = if norm {
        vec![columns as u64]
    } else {
        vec![columns as u64, rows as u64]
    };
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
fn read_bf16(
    artifact: &mut super::Qwen4ExpArtifact,
    descriptor: RoleDescriptor,
) -> InputResult<Box<[u16]>> {
    let (role, columns, rows, _) = descriptor;
    let kind = artifact
        .tensor(role)
        .map_err(|_| InputBindingError::Geometry)?
        .kind();
    let row_bytes = columns
        .checked_mul(if kind == 30 { 2 } else { 4 })
        .ok_or(InputBindingError::Geometry)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(
            columns
                .checked_mul(rows)
                .ok_or(InputBindingError::Geometry)?,
        )
        .map_err(|_| InputBindingError::Allocation)?;
    let limit = row_bytes
        .checked_mul(rows)
        .ok_or(InputBindingError::Geometry)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(limit)
        .map_err(|_| InputBindingError::Allocation)?;
    artifact
        .stream_rows(role, 0, rows as u64, |chunk| {
            if bytes
                .len()
                .checked_add(chunk.len())
                .is_none_or(|n| n > limit)
            {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            bytes.extend_from_slice(chunk);
            Ok(())
        })
        .map_err(|_| InputBindingError::Read)?;
    if bytes.len() != limit {
        return Err(InputBindingError::Read);
    }
    for bytes in bytes.chunks_exact(row_bytes) {
        if kind == 0 {
            for chunk in bytes.as_chunks::<4>().0 {
                values.push(exact_bf16(u32::from_le_bytes(*chunk))?);
            }
        } else {
            for chunk in bytes.as_chunks::<2>().0 {
                let word = u16::from_le_bytes(*chunk);
                if !f32::from_bits(u32::from(word) << 16).is_finite() {
                    return Err(InputBindingError::NonFinite);
                }
                values.push(word);
            }
        }
    }
    Ok(values.into_boxed_slice())
}

fn read_row(
    artifact: &mut super::Qwen4ExpArtifact,
    role: TensorRole,
    row: u64,
    limit: usize,
) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(limit)
        .map_err(|_| InputBindingError::Allocation)?;
    artifact
        .stream_row(role, row, |chunk| {
            if bytes
                .len()
                .checked_add(chunk.len())
                .is_none_or(|end| end > limit)
            {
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
mod tests {
    use super::*;
    #[test]
    fn gr_binding_accepts_only_exact_finite_bf16_containers() {
        for bits in [0, 0x80000000, 0x3f800000, 0x00010000, 0x7f7f0000] {
            assert_eq!(u32::from(exact_bf16(bits).unwrap()) << 16, bits);
        }
        assert_eq!(
            exact_bf16(0x3f800001),
            Err(InputBindingError::UnsupportedKind)
        );
        for bits in [0x7f800000, 0xff800000, 0x7fc00000] {
            assert_eq!(exact_bf16(bits), Err(InputBindingError::NonFinite));
        }
    }
    #[test]
    fn gr_binding_freezes_role_shapes_and_final_has_no_injection() {
        assert!(role_set(GrRole::Final, 48).unwrap()[3].is_none());
        assert_eq!(
            role_set(GrRole::Attention(48), 48),
            Err(InputBindingError::Range)
        );
        assert_eq!(
            validate_descriptor(30, &[10240, 320], 6553600, 10240, 320, false),
            Ok(())
        );
        assert_eq!(
            validate_descriptor(0, &[10240, 320], 13107200, 10240, 320, false),
            Ok(())
        );
        assert_eq!(
            validate_descriptor(30, &[320, 10240], 6553600, 10240, 320, false),
            Err(InputBindingError::Geometry)
        );
        assert_eq!(
            validate_descriptor(0, &[10240], 40960, 10240, 1, true),
            Ok(())
        );
        assert_eq!(
            validate_descriptor(30, &[10240], 20480, 10240, 1, true),
            Err(InputBindingError::UnsupportedKind)
        );
    }
}
