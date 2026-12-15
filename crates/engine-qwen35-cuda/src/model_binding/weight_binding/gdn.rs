//! Bounded GDN rows from the retained verified artifact; no reopened paths.
// Original core/layer.cpp46 RMS_EPS, not a nearby rounded metadata value.
const NATIVE_EPSILON: f32 = 1.0e-6;
use super::part_rows::stream_part_rows;
use super::{
    BindingIdentity, BoundLayerKind, InputBindingError as E, InputResult, LayerRole, ModelBinding, Qwen4ExpArtifact,
    TensorRole, TensorSignature,
};
use leleka_cuda_driver::Dims;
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
    /// The first row of this matrix in its tensor and the rows of the tensor: a fused tensor holds two matrices.
    first: usize,
    tensor_rows: usize,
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
        super::decode::row_bytes(m.kind, m.columns)?.checked_mul(m.rows).ok_or(E::Geometry)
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
    if matches!(kind, 0 | 30) {
        return Ok(GdnMatrixKind::Bf16);
    }
    if bf16_only {
        return Err(E::UnsupportedKind);
    }
    quantised_kind(kind).ok_or(E::UnsupportedKind)
}
fn quantised_kind(kind: u32) -> Option<GdnMatrixKind> {
    match kind {
        8 => Some(GdnMatrixKind::Q8_0),
        12 => Some(GdnMatrixKind::Q4K),
        13 => Some(GdnMatrixKind::Q5K),
        14 => Some(GdnMatrixKind::Q6K),
        20 => Some(GdnMatrixKind::Iq4Nl),
        23 => Some(GdnMatrixKind::Iq4Xs),
        _ => None,
    }
}
fn descriptor(tensor: TensorSignature<'_>, columns: usize, rows: usize, bf16_only: bool) -> InputResult<()> {
    let TensorSignature { kind: kind_value, shape, bytes } = tensor;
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
/// The GDN geometry and epsilon the artifact's metadata must carry.
fn check_gdn_topology(artifact: &mut Qwen4ExpArtifact, d: Dims) -> InputResult<()> {
    let t = artifact.topology();
    let found = [
        t.ssm_conv_kernel(),
        t.ssm_state_size(),
        t.ssm_group_count(),
        t.ssm_time_step_rank(),
        t.ssm_inner_size(),
        t.embedding_length(),
    ];
    let expected = [4, d.state_size, d.key_heads, d.value_heads, d.value_width(), d.n];
    if found.map(|value| value as usize) != expected {
        return Err(E::Metadata);
    }
    let metadata_epsilon = t.rms_epsilon() as f32;
    if !metadata_epsilon.is_finite() || metadata_epsilon < 0.0 {
        return Err(E::Metadata);
    }
    Ok(())
}
fn gdn_role(layer: u8, role: LayerRole) -> TensorRole {
    TensorRole::Layer { layer, role }
}
/// Where one projection lives: its tensor, input columns, first row and rows in it, and the rows of the tensor.
type Placement = (LayerRole, usize, [usize; 3]);
/// qkv, gate, alpha, beta and out. A file either has the first four as four tensors, or fuses qkv with the gate (qkv
/// rows first) and beta with alpha (beta rows first).
fn gdn_placements(d: Dims, fused: bool) -> [Placement; 5] {
    let (n, channels, value, heads) = (d.n, d.conv_channels(), d.value_width(), d.value_heads);
    let out = (LayerRole::SsmOut, value, [0, n, n]);
    if fused {
        let (gate_rows, ab_rows) = (channels + value, 2 * heads);
        return [
            (LayerRole::AttnQkvGate, n, [0, channels, gate_rows]),
            (LayerRole::AttnQkvGate, n, [channels, value, gate_rows]),
            (LayerRole::SsmBetaAlpha, n, [heads, heads, ab_rows]),
            (LayerRole::SsmBetaAlpha, n, [0, heads, ab_rows]),
            out,
        ];
    }
    [
        (LayerRole::AttnQkv, n, [0, channels, channels]),
        (LayerRole::AttnGate, n, [0, value, value]),
        (LayerRole::SsmAlpha, n, [0, heads, heads]),
        (LayerRole::SsmBeta, n, [0, heads, heads]),
        out,
    ]
}
/// The five projection matrices of a GDN layer, each admitted against its expected geometry.
fn gdn_matrices(artifact: &mut Qwen4ExpArtifact, layer: u8, dims: Dims) -> InputResult<[Matrix; 5]> {
    let fused = artifact.tensor(gdn_role(layer, LayerRole::AttnQkvGate)).is_ok();
    let empty = gdn_role(layer, LayerRole::SsmOut);
    let mut matrices = [Matrix { role: empty, kind: 0, columns: 0, rows: 0, first: 0, tensor_rows: 0 }; 5];
    for (i, (r, columns, [first, rows, tensor_rows])) in gdn_placements(dims, fused).into_iter().enumerate() {
        let role = gdn_role(layer, r);
        let d = artifact.tensor(role).map_err(|_| E::Geometry)?;
        descriptor(TensorSignature::of(d), columns, tensor_rows, i == 2 || i == 3)?;
        matrices[i] = Matrix { role, kind: d.kind(), columns, rows, first, tensor_rows };
    }
    Ok(matrices)
}
/// Whole small-weight set admitted before allocation/read.
fn admit_small_weights(artifact: &mut Qwen4ExpArtifact, layer: u8, dims: Dims) -> InputResult<()> {
    let (channels, heads) = (dims.conv_channels() as u64, dims.value_heads as u64);
    for (r, shape) in [
        (LayerRole::SsmConv1d, &[4, channels][..]),
        (LayerRole::SsmA, &[heads][..]),
        (LayerRole::SsmDtBias, &[heads][..]),
        (LayerRole::SsmNorm, &[dims.state_size as u64][..]),
    ] {
        let d = artifact.tensor(gdn_role(layer, r)).map_err(|_| E::Geometry)?;
        if d.kind() != 0 || d.dimensions() != shape || d.byte_length() != shape.iter().product::<u64>() * 4 {
            return Err(E::Geometry);
        }
    }
    Ok(())
}
/// The packed source rows `[first, first + count)` of a matrix, exactly `row_size * count` bytes.
fn read_packed_rows(
    artifact: &mut Qwen4ExpArtifact,
    m: &Matrix,
    (first, count): (usize, usize),
    row_size: usize,
) -> InputResult<Vec<u8>> {
    let mut packed = Vec::new();
    let limit = row_size.checked_mul(count).ok_or(E::Geometry)?;
    packed.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    let from = m.first.checked_add(first).ok_or(E::Range)?;
    stream_part_rows(artifact, m.role, (from, count), m.tensor_rows, |chunk| {
        if packed.len().checked_add(chunk.len()).is_none_or(|n| n > limit) {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        packed.extend_from_slice(chunk);
        Ok(())
    })
    .map_err(|_| E::Read)?;
    if packed.len() != limit {
        return Err(E::Read);
    }
    Ok(packed)
}
/// The device representation of the packed rows: BF16 words narrowed exactly, quantised rows validated and kept.
fn append_gdn_rows(bytes: &mut Vec<u8>, packed: &[u8], m: &Matrix, row_size: usize) -> InputResult<()> {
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
    Ok(())
}
/// The bound tensor of a matrix still has the kind, shape and extent the matrix was admitted with.
fn admit_block_tensor(artifact: &mut Qwen4ExpArtifact, m: &Matrix, bf16_only: bool) -> InputResult<()> {
    let d = artifact.tensor(m.role).map_err(|_| E::Geometry)?;
    if d.kind() != m.kind {
        return Err(E::Geometry);
    }
    descriptor(TensorSignature::of(d), m.columns, m.tensor_rows, bf16_only)
}
impl ModelBinding {
    pub(crate) fn gdn_weights(&self, layer: u32) -> InputResult<GdnWeights> {
        let d = self.ordered_layers().get(layer as usize).ok_or(E::Range)?;
        if d.index() != layer || d.kind() != BoundLayerKind::Gdn {
            return Err(E::Geometry);
        }
        let dims = self.dims();
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        check_gdn_topology(&mut artifact, dims)?;
        let epsilon = NATIVE_EPSILON;
        let layer8 = u8::try_from(layer).map_err(|_| E::Range)?;
        let matrices = gdn_matrices(&mut artifact, layer8, dims)?;
        admit_small_weights(&mut artifact, layer8, dims)?;
        let (conv, a, dt, norm) = read_small_weights(&mut artifact, layer8, dims)?;
        Ok(GdnWeights { binding: self.identity(), layer, matrices, conv, a, dt, norm, epsilon })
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
        let bf16_only = matches!(role, GdnMatrixRole::Alpha | GdnMatrixRole::Beta);
        let bytes = read_block_bytes(&mut artifact, &m, bf16_only, (first, count))?;
        Ok(GdnWeightBlock {
            kind: kind(m.kind, false)?,
            columns: m.columns,
            rows: count,
            bytes: bytes.into_boxed_slice(),
        })
    }
}
/// The device bytes of the rows `[first, first + count)` of an admitted matrix.
fn read_block_bytes(
    artifact: &mut Qwen4ExpArtifact,
    m: &Matrix,
    bf16_only: bool,
    (first, count): (usize, usize),
) -> InputResult<Vec<u8>> {
    admit_block_tensor(artifact, m, bf16_only)?;
    let row_size = super::decode::row_bytes(m.kind, m.columns)?;
    let output_row = if m.kind == 0 { m.columns.checked_mul(2).ok_or(E::Geometry)? } else { row_size };
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(output_row.checked_mul(count).ok_or(E::Geometry)?).map_err(|_| E::Allocation)?;
    let packed = read_packed_rows(artifact, m, (first, count), row_size)?;
    append_gdn_rows(&mut bytes, &packed, m, row_size)?;
    Ok(bytes)
}
/// The conv, A, dt-bias and norm vectors of a GDN layer, in this order.
type SmallWeights = (Box<[f32]>, Box<[f32]>, Box<[f32]>, Box<[f32]>);

/// The conv, A, dt-bias and norm vectors of a GDN layer, read in this order.
fn read_small_weights(artifact: &mut Qwen4ExpArtifact, layer: u8, dims: Dims) -> InputResult<SmallWeights> {
    let conv = read_f32(artifact, gdn_role(layer, LayerRole::SsmConv1d), 4, dims.conv_channels())?;
    let a = read_f32(artifact, gdn_role(layer, LayerRole::SsmA), dims.value_heads, 1)?;
    let dt = read_f32(artifact, gdn_role(layer, LayerRole::SsmDtBias), dims.value_heads, 1)?;
    let norm = read_f32(artifact, gdn_role(layer, LayerRole::SsmNorm), dims.state_size, 1)?;
    Ok((conv, a, dt, norm))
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
fn read_f32(artifact: &mut Qwen4ExpArtifact, role: TensorRole, columns: usize, rows: usize) -> InputResult<Box<[f32]>> {
    let mut values = Vec::new();
    values.try_reserve_exact(columns.checked_mul(rows).ok_or(E::Geometry)?).map_err(|_| E::Allocation)?;
    let limit = columns.checked_mul(rows).and_then(|n| n.checked_mul(4)).ok_or(E::Geometry)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    artifact
        .stream_rows(role, 0, rows as u64, |chunk| {
            if bytes.len().checked_add(chunk.len()).is_none_or(|n| n > limit) {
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
fn read_row(artifact: &mut Qwen4ExpArtifact, role: TensorRole, row: u64, limit: usize) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    artifact
        .stream_row(role, row, |chunk| {
            if bytes.len().checked_add(chunk.len()).is_none_or(|end| end > limit) {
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
mod tests;
