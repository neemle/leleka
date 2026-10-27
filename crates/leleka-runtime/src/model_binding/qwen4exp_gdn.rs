//! Bounded GDN rows from the retained verified artifact; no reopened paths.
// Original core/layer.cpp46 RMS_EPS, not a nearby rounded metadata value.
const NATIVE_EPSILON: f32 = 1.0e-6;
use super::{
    BindingIdentity, BoundLayerKind, InputBindingError as E, InputResult, LayerRole, ModelBinding,
    Qwen4ExpArtifact, TensorRole,
};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GdnMatrixRole {
    Qkv,
    Z,
    Alpha,
    Beta,
    Out,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GdnMatrixKind {
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    Iq4Xs,
}
#[derive(Clone, Copy)]
struct Matrix {
    role: TensorRole,
    kind: u32,
    columns: usize,
    rows: usize,
}
pub(crate) struct GdnWeights {
    binding: BindingIdentity,
    layer: u32,
    matrices: [Matrix; 5],
    conv: Box<[f32]>,
    a: Box<[f32]>,
    dt: Box<[f32]>,
    norm: Box<[f32]>,
    epsilon: f32,
}
impl GdnWeights {
    pub(crate) fn source_bytes(&self, role: GdnMatrixRole) -> InputResult<usize> {
        let m = self.matrices[index(role)];
        super::decode::row_bytes(m.kind, m.columns)?
            .checked_mul(m.rows)
            .ok_or(E::Geometry)
    }
    pub(crate) fn layer(&self) -> u32 {
        self.layer
    }
    pub(crate) fn conv(&self) -> &[f32] {
        &self.conv
    }
    pub(crate) fn a(&self) -> &[f32] {
        &self.a
    }
    pub(crate) fn dt(&self) -> &[f32] {
        &self.dt
    }
    pub(crate) fn norm(&self) -> &[f32] {
        &self.norm
    }
    pub(crate) fn epsilon(&self) -> f32 {
        self.epsilon
    }
    pub(crate) fn shape(&self, role: GdnMatrixRole) -> (usize, usize) {
        let m = self.matrices[index(role)];
        (m.columns, m.rows)
    }
}
pub(crate) struct GdnWeightBlock {
    kind: GdnMatrixKind,
    columns: usize,
    rows: usize,
    bytes: Box<[u8]>,
}
impl GdnWeightBlock {
    pub(crate) fn kind(&self) -> GdnMatrixKind {
        self.kind
    }
    pub(crate) fn columns(&self) -> usize {
        self.columns
    }
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
fn index(role: GdnMatrixRole) -> usize {
    match role {
        GdnMatrixRole::Qkv => 0,
        GdnMatrixRole::Z => 1,
        GdnMatrixRole::Alpha => 2,
        GdnMatrixRole::Beta => 3,
        GdnMatrixRole::Out => 4,
    }
}
fn kind(kind: u32, bf16_only: bool) -> InputResult<GdnMatrixKind> {
    Ok(match kind {
        0 | 30 => GdnMatrixKind::Bf16,
        8 if !bf16_only => GdnMatrixKind::Q8_0,
        12 if !bf16_only => GdnMatrixKind::Q4K,
        13 if !bf16_only => GdnMatrixKind::Q5K,
        14 if !bf16_only => GdnMatrixKind::Q6K,
        20 if !bf16_only => GdnMatrixKind::Iq4Nl,
        23 if !bf16_only => GdnMatrixKind::Iq4Xs,
        _ => return Err(E::UnsupportedKind),
    })
}
fn descriptor(
    kind_value: u32,
    shape: &[u64],
    bytes: u64,
    columns: usize,
    rows: usize,
    bf16_only: bool,
) -> InputResult<()> {
    kind(kind_value, bf16_only)?;
    if shape != [columns as u64, rows as u64] {
        return Err(E::Geometry);
    }
    let row = super::decode::row_bytes(kind_value, columns)?;
    if row.checked_mul(rows).ok_or(E::Geometry)? as u64 != bytes {
        return Err(E::Geometry);
    }
    Ok(())
}
impl ModelBinding {
    pub(crate) fn gdn_weights(&self, layer: u32) -> InputResult<GdnWeights> {
        let d = self.ordered_layers().get(layer as usize).ok_or(E::Range)?;
        if d.index() != layer || d.kind() != BoundLayerKind::Gdn {
            return Err(E::Geometry);
        }
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let t = artifact.topology();
        if (
            t.ssm_conv_kernel(),
            t.ssm_state_size(),
            t.ssm_group_count(),
            t.ssm_time_step_rank(),
            t.ssm_inner_size(),
            t.embedding_length(),
        ) != (4, 128, 16, 48, 6144, 2560)
        {
            return Err(E::Metadata);
        }
        let metadata_epsilon = t.rms_epsilon() as f32;
        let epsilon = NATIVE_EPSILON;
        if !metadata_epsilon.is_finite() || metadata_epsilon < 0.0 {
            return Err(E::Metadata);
        }
        let layer8 = u8::try_from(layer).map_err(|_| E::Range)?;
        let role = |role| TensorRole::Layer {
            layer: layer8,
            role,
        };
        let definitions = [
            (LayerRole::AttnQkv, 2560, 10240),
            (LayerRole::AttnGate, 2560, 6144),
            (LayerRole::SsmAlpha, 2560, 48),
            (LayerRole::SsmBeta, 2560, 48),
            (LayerRole::SsmOut, 6144, 2560),
        ];
        let mut matrices = [Matrix {
            role: role(LayerRole::AttnQkv),
            kind: 0,
            columns: 0,
            rows: 0,
        }; 5];
        for (i, (r, c, n)) in definitions.into_iter().enumerate() {
            let r = role(r);
            let d = artifact.tensor(r).map_err(|_| E::Geometry)?;
            descriptor(
                d.kind(),
                d.dimensions(),
                d.byte_length(),
                c,
                n,
                i == 2 || i == 3,
            )?;
            matrices[i] = Matrix {
                role: r,
                kind: d.kind(),
                columns: c,
                rows: n,
            };
        }
        // Whole small-weight set admitted before allocation/read.
        for (r, shape, count) in [
            (LayerRole::SsmConv1d, &[4, 10240][..], 40960),
            (LayerRole::SsmA, &[48][..], 48),
            (LayerRole::SsmDtBias, &[48][..], 48),
            (LayerRole::SsmNorm, &[128][..], 128),
        ] {
            let d = artifact.tensor(role(r)).map_err(|_| E::Geometry)?;
            if d.kind() != 0 || d.dimensions() != shape || d.byte_length() != count * 4 {
                return Err(E::Geometry);
            }
        }
        let conv = read_f32(&mut artifact, role(LayerRole::SsmConv1d), 4, 10240)?;
        let a = read_f32(&mut artifact, role(LayerRole::SsmA), 48, 1)?;
        let dt = read_f32(&mut artifact, role(LayerRole::SsmDtBias), 48, 1)?;
        let norm = read_f32(&mut artifact, role(LayerRole::SsmNorm), 128, 1)?;
        Ok(GdnWeights {
            binding: self.identity(),
            layer,
            matrices,
            conv,
            a,
            dt,
            norm,
            epsilon,
        })
    }
    pub(crate) fn gdn_matrix_block(
        &self,
        weights: &GdnWeights,
        role: GdnMatrixRole,
        first: usize,
        count: usize,
    ) -> InputResult<GdnWeightBlock> {
        if !weights.binding.matches(&self.identity()) || weights.layer >= self.layer_count() {
            return Err(E::Geometry);
        }
        let m = weights.matrices[index(role)];
        if first != 0 || count != m.rows {
            block_range(first, count, m.rows)?;
        }
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let d = artifact.tensor(m.role).map_err(|_| E::Geometry)?;
        if d.kind() != m.kind {
            return Err(E::Geometry);
        }
        descriptor(
            d.kind(),
            d.dimensions(),
            d.byte_length(),
            m.columns,
            m.rows,
            matches!(role, GdnMatrixRole::Alpha | GdnMatrixRole::Beta),
        )?;
        let row_size = super::decode::row_bytes(m.kind, m.columns)?;
        let output_row = if m.kind == 0 {
            m.columns.checked_mul(2).ok_or(E::Geometry)?
        } else {
            row_size
        };
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(output_row.checked_mul(count).ok_or(E::Geometry)?)
            .map_err(|_| E::Allocation)?;
        let mut packed = Vec::new();
        let limit = row_size.checked_mul(count).ok_or(E::Geometry)?;
        packed.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
        artifact
            .stream_rows(m.role, first as u64, count as u64, |chunk| {
                if packed
                    .len()
                    .checked_add(chunk.len())
                    .is_none_or(|n| n > limit)
                {
                    return Err(std::io::ErrorKind::InvalidData.into());
                }
                packed.extend_from_slice(chunk);
                Ok(())
            })
            .map_err(|_| E::Read)?;
        if packed.len() != limit {
            return Err(E::Read);
        }
        for row in packed.chunks_exact(row_size) {
            if m.kind == 0 {
                for word in row.as_chunks::<4>().0 {
                    bytes.extend_from_slice(&exact_bf16(u32::from_le_bytes(*word))?.to_le_bytes());
                }
            } else {
                let _finite_row = super::decode::row(m.kind, row, m.columns)?;
                bytes.extend_from_slice(row);
            }
        }
        Ok(GdnWeightBlock {
            kind: kind(m.kind, false)?,
            columns: m.columns,
            rows: count,
            bytes: bytes.into_boxed_slice(),
        })
    }
}
fn block_range(first: usize, count: usize, rows: usize) -> InputResult<()> {
    if count == 0 || count > 64 || first.checked_add(count).is_none_or(|end| end > rows) {
        return Err(E::Range);
    }
    Ok(())
}
fn exact_bf16(bits: u32) -> InputResult<u16> {
    if !f32::from_bits(bits).is_finite() {
        return Err(E::NonFinite);
    }
    if bits & 0xffff != 0 {
        return Err(E::UnsupportedKind);
    }
    Ok((bits >> 16) as u16)
}
fn read_f32(
    artifact: &mut Qwen4ExpArtifact,
    role: TensorRole,
    columns: usize,
    rows: usize,
) -> InputResult<Box<[f32]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(columns.checked_mul(rows).ok_or(E::Geometry)?)
        .map_err(|_| E::Allocation)?;
    let limit = columns
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(4))
        .ok_or(E::Geometry)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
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
        .map_err(|_| E::Read)?;
    if bytes.len() != limit {
        return Err(E::Read);
    }
    for word in bytes.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*word);
        if !value.is_finite() {
            return Err(E::NonFinite);
        }
        values.push(value);
    }
    Ok(values.into_boxed_slice())
}
fn read_row(
    artifact: &mut Qwen4ExpArtifact,
    role: TensorRole,
    row: u64,
    limit: usize,
) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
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
        .map_err(|_| E::Read)?;
    if bytes.len() != limit {
        return Err(E::Read);
    }
    Ok(bytes)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn epsilon_is_exact_original_layer_operand() {
        assert_eq!(NATIVE_EPSILON.to_bits(), 0x358637bd);
        let admitted_nearby_metadata = 1.0e-6_f64 + 5.0e-13;
        assert_ne!(
            (admitted_nearby_metadata as f32).to_bits(),
            NATIVE_EPSILON.to_bits()
        );
    }
    #[test]
    fn closed_projection_kinds_and_exact_containers() {
        for k in [0, 8, 12, 13, 14, 20, 23, 30] {
            assert!(kind(k, false).is_ok());
        }
        for k in [1, 18, 21, 22, 42, u32::MAX] {
            assert_eq!(kind(k, false), Err(E::UnsupportedKind));
        }
        for k in [8, 12, 13, 14, 20, 23] {
            assert_eq!(kind(k, true), Err(E::UnsupportedKind));
        }
        assert_eq!(exact_bf16(0x80000000), Ok(0x8000));
        assert_eq!(exact_bf16(0x3f800001), Err(E::UnsupportedKind));
        assert_eq!(exact_bf16(0x7f800000), Err(E::NonFinite));
    }
    #[test]
    fn fixed_shapes_and_bounded_rows_before_read() {
        assert_eq!(
            descriptor(30, &[2560, 10240], 52428800, 2560, 10240, false),
            Ok(())
        );
        assert_eq!(
            descriptor(30, &[10240, 2560], 52428800, 2560, 10240, false),
            Err(E::Geometry)
        );
        assert_eq!(
            descriptor(13, &[2560, 48], 84480, 2560, 48, true),
            Err(E::UnsupportedKind)
        );
        for (first, count) in [(0, 0), (0, 65), (usize::MAX, 1), (10239, 2)] {
            assert_eq!(block_range(first, count, 10240), Err(E::Range));
        }
        assert_eq!(block_range(10176, 64, 10240), Ok(()));
    }
}
