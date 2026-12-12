//! Closed QSA descriptors and bounded rows from the retained verified artifact.
use super::{
    BindingIdentity, BoundLayerKind, InputBindingError as E, InputResult, LayerRole, ModelBinding, Qwen4ExpArtifact,
    TensorRole, TensorSignature,
};
use leleka_cuda_driver::Dims;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum QsaMatrixRole {
    Q,
    K,
    V,
    IndexQ,
    IndexK,
    Out,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum QsaMatrixKind {
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
}
#[derive(Clone, Copy)]
struct Matrix {
    role: TensorRole,
    kind: u32,
    columns: usize,
    rows: usize,
}
pub(crate) struct QsaWeights {
    binding: BindingIdentity,
    layer: u32,
    matrices: [Matrix; 6],
    norms: [Box<[f32]>; 4],
}
impl QsaWeights {
    pub(crate) fn source_bytes(&self, role: QsaMatrixRole) -> InputResult<usize> {
        let m = self.matrices[index(role)];
        super::decode::row_bytes(m.kind, m.columns)?.checked_mul(m.rows).ok_or(E::Geometry)
    }
    pub(crate) fn layer(&self) -> u32 {
        self.layer
    }
    pub(crate) fn matches(&self, binding: &BindingIdentity, layer: u32) -> bool {
        self.binding.matches(binding) && self.layer == layer
    }
    pub(crate) fn shape(&self, role: QsaMatrixRole) -> (usize, usize) {
        let m = self.matrices[index(role)];
        (m.columns, m.rows)
    }
    pub(crate) fn q_norm(&self) -> &[f32] {
        &self.norms[0]
    }
    pub(crate) fn k_norm(&self) -> &[f32] {
        &self.norms[1]
    }
    pub(crate) fn index_q_norm(&self) -> &[f32] {
        &self.norms[2]
    }
    pub(crate) fn index_k_norm(&self) -> &[f32] {
        &self.norms[3]
    }
}
pub(crate) struct QsaWeightBlock {
    kind: QsaMatrixKind,
    columns: usize,
    rows: usize,
    bytes: Box<[u8]>,
}
impl QsaWeightBlock {
    pub(crate) fn kind(&self) -> QsaMatrixKind {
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
fn index(role: QsaMatrixRole) -> usize {
    match role {
        QsaMatrixRole::Q => 0,
        QsaMatrixRole::K => 1,
        QsaMatrixRole::V => 2,
        QsaMatrixRole::IndexQ => 3,
        QsaMatrixRole::IndexK => 4,
        QsaMatrixRole::Out => 5,
    }
}
fn kind_permitted(value: u32, role: QsaMatrixRole) -> bool {
    match role {
        QsaMatrixRole::Q => matches!(value, 12 | 13 | 14 | 23),
        QsaMatrixRole::K => matches!(value, 14 | 23 | 30),
        QsaMatrixRole::V => matches!(value, 13 | 14 | 30),
        QsaMatrixRole::IndexQ | QsaMatrixRole::IndexK => value == 30,
        QsaMatrixRole::Out => matches!(value, 8 | 12 | 13 | 14 | 23),
    }
}
fn kind(value: u32, role: QsaMatrixRole) -> InputResult<QsaMatrixKind> {
    if !kind_permitted(value, role) {
        return Err(E::UnsupportedKind);
    }
    Ok(match value {
        30 => QsaMatrixKind::Bf16,
        8 => QsaMatrixKind::Q8_0,
        12 => QsaMatrixKind::Q4K,
        13 => QsaMatrixKind::Q5K,
        14 => QsaMatrixKind::Q6K,
        23 => QsaMatrixKind::Iq4Xs,
        _ => return Err(E::UnsupportedKind),
    })
}
fn descriptor(tensor: TensorSignature<'_>, role: QsaMatrixRole, columns: usize, rows: usize) -> InputResult<()> {
    let TensorSignature { kind: value, shape, bytes } = tensor;
    kind(value, role)?;
    if shape != [columns as u64, rows as u64] {
        return Err(E::Geometry);
    }
    let row = super::decode::row_bytes(value, columns)?;
    if row.checked_mul(rows).ok_or(E::Geometry)? as u64 != bytes {
        return Err(E::Geometry);
    }
    Ok(())
}
fn finish_qsa_block(
    m: Matrix,
    role: QsaMatrixRole,
    count: usize,
    row: usize,
    bytes: Vec<u8>,
) -> InputResult<QsaWeightBlock> {
    for packed in bytes.chunks_exact(row) {
        let _finite = super::decode::row(m.kind, packed, m.columns)?;
    }
    Ok(QsaWeightBlock { kind: kind(m.kind, role)?, columns: m.columns, rows: count, bytes: bytes.into_boxed_slice() })
}
fn check_qsa_topology(a: &Qwen4ExpArtifact, d: Dims, trained_context: u32) -> InputResult<()> {
    let t = a.topology();
    let found = [
        t.embedding_length(),
        t.attention_head_count(),
        t.attention_head_count_kv(),
        t.attention_key_length(),
        t.attention_value_length(),
        t.rope_dimension_count(),
        t.indexer_head_count(),
        t.indexer_key_length(),
        t.indexer_top_k(),
    ];
    let widths = [d.n, d.heads, d.kv_heads, d.head_dim, d.head_dim, 64, d.index_heads, d.index_dim, d.index_top_k];
    if found.map(|value| value as usize) != widths
        || t.context_length() != trained_context
        || t.rope_frequency_base() != 10_000_000.0
        || !t.rms_epsilon().is_finite()
        || (t.rms_epsilon() - 1.0e-6).abs() > 1.0e-12
    {
        return Err(E::Metadata);
    }
    Ok(())
}
fn qsa_role(layer: u8, role: LayerRole) -> TensorRole {
    TensorRole::Layer { layer, role }
}
/// `(role, tensor, columns, rows)` of the six matrices of a sparse attention layer.
fn qsa_shapes(d: Dims) -> [(QsaMatrixRole, LayerRole, usize, usize); 6] {
    let (n, kv, index) = (d.n, d.kv_heads * d.head_dim, d.index_dim);
    [
        (QsaMatrixRole::Q, LayerRole::AttnQ, n, d.heads * 2 * d.head_dim),
        (QsaMatrixRole::K, LayerRole::AttnK, n, kv),
        (QsaMatrixRole::V, LayerRole::AttnV, n, kv),
        (QsaMatrixRole::IndexQ, LayerRole::IndexerQProj, n, d.index_heads * index),
        (QsaMatrixRole::IndexK, LayerRole::IndexerKProj, n, index),
        (QsaMatrixRole::Out, LayerRole::AttnOutput, d.heads * d.head_dim, n),
    ]
}
fn admit_qsa_matrices(a: &mut Qwen4ExpArtifact, layer8: u8, dims: Dims) -> InputResult<[Matrix; 6]> {
    let mut matrices = [Matrix { role: qsa_role(layer8, LayerRole::AttnQ), kind: 0, columns: 0, rows: 0 }; 6];
    for (r, l, c, n) in qsa_shapes(dims) {
        let tensor = a.tensor(qsa_role(layer8, l)).map_err(|_| E::Geometry)?;
        descriptor(TensorSignature::of(tensor), r, c, n)?;
        matrices[index(r)] = Matrix { role: qsa_role(layer8, l), kind: tensor.kind(), columns: c, rows: n };
    }
    Ok(matrices)
}
fn read_qsa_norms(a: &mut Qwen4ExpArtifact, layer8: u8, d: Dims) -> InputResult<[Box<[f32]>; 4]> {
    let norms = [
        (LayerRole::AttnQNorm, d.head_dim),
        (LayerRole::AttnKNorm, d.head_dim),
        (LayerRole::IndexerQNorm, d.index_dim),
        (LayerRole::IndexerKNorm, d.index_dim),
    ];
    for (r, n) in norms {
        let tensor = a.tensor(qsa_role(layer8, r)).map_err(|_| E::Geometry)?;
        if tensor.kind() != 0 || tensor.dimensions() != [n as u64] || tensor.byte_length() != n as u64 * 4 {
            return Err(E::Geometry);
        }
    }
    let [q, k, iq, ik] = norms.map(|(r, n)| (qsa_role(layer8, r), n));
    let (q, k) = (read_norm(a, q.0, q.1)?, read_norm(a, k.0, k.1)?);
    let (iq, ik) = (read_norm(a, iq.0, iq.1)?, read_norm(a, ik.0, ik.1)?);
    Ok([q, k, iq, ik])
}
fn stream_qsa_rows(
    a: &mut Qwen4ExpArtifact,
    m: Matrix,
    first: usize,
    count: usize,
    row: usize,
) -> InputResult<Vec<u8>> {
    let limit = row.checked_mul(count).ok_or(E::Geometry)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    a.stream_rows(m.role, first as u64, count as u64, |chunk| {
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
    Ok(bytes)
}
fn check_qsa_block_tensor(a: &mut Qwen4ExpArtifact, m: &Matrix, role: QsaMatrixRole) -> InputResult<()> {
    let tensor = a.tensor(m.role).map_err(|_| E::Geometry)?;
    if tensor.kind() != m.kind {
        return Err(E::Geometry);
    }
    descriptor(TensorSignature::of(tensor), role, m.columns, m.rows)
}
impl ModelBinding {
    pub(crate) fn qsa_weights(&self, layer: u32) -> InputResult<QsaWeights> {
        let bound = self.ordered_layers().get(layer as usize).ok_or(E::Range)?;
        if bound.kind() != BoundLayerKind::Qsa || layer % 4 != 3 {
            return Err(E::Geometry);
        }
        let dims = self.dims();
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        check_qsa_topology(&a, dims, self.serving.kernel_set.geometry.context_length)?;
        let layer8 = u8::try_from(layer).map_err(|_| E::Range)?;
        let matrices = admit_qsa_matrices(&mut a, layer8, dims)?;
        let norms = read_qsa_norms(&mut a, layer8, dims)?;
        Ok(QsaWeights { binding: self.identity(), layer, matrices, norms })
    }
    pub(crate) fn qsa_matrix_block(
        &self,
        w: &QsaWeights,
        role: QsaMatrixRole,
        first: usize,
        count: usize,
    ) -> InputResult<QsaWeightBlock> {
        if !w.matches(&self.identity(), w.layer) {
            return Err(E::Metadata);
        }
        let m = w.matrices[index(role)];
        if first != 0 || count != m.rows {
            block_range(first, count, m.rows)?;
        }
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        check_qsa_block_tensor(&mut a, &m, role)?;
        let row = super::decode::row_bytes(m.kind, m.columns)?;
        let bytes = stream_qsa_rows(&mut a, m, first, count, row)?;
        finish_qsa_block(m, role, count, row, bytes)
    }
}
fn block_range(first: usize, count: usize, rows: usize) -> InputResult<()> {
    if count == 0 || count > 64 || first.checked_add(count).is_none_or(|n| n > rows) {
        return Err(E::Range);
    }
    Ok(())
}
fn read_row(a: &mut Qwen4ExpArtifact, role: TensorRole, row: u64, limit: usize) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    a.stream_row(role, row, |chunk| {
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
    Ok(bytes)
}
fn read_norm(a: &mut Qwen4ExpArtifact, role: TensorRole, n: usize) -> InputResult<Box<[f32]>> {
    let bytes = read_row(a, role, 0, n * 4)?;
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| E::Allocation)?;
    for word in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*word);
        if !v.is_finite() {
            return Err(E::NonFinite);
        }
        values.push(v);
    }
    Ok(values.into_boxed_slice())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_role_kind_is_not_a_layer_three_guess() {
        for k in [12, 13, 14, 23] {
            assert!(kind(k, QsaMatrixRole::Q).is_ok());
        }
        assert_eq!(kind(13, QsaMatrixRole::K), Err(E::UnsupportedKind));
        assert_eq!(kind(23, QsaMatrixRole::V), Err(E::UnsupportedKind));
        assert_eq!(kind(0, QsaMatrixRole::IndexQ), Err(E::UnsupportedKind));
        assert_eq!(kind(30, QsaMatrixRole::IndexQ), Ok(QsaMatrixKind::Bf16));
    }
    /// Columns, rows and the ggml types of the published Qwen4-35B file's sparse attention matrices.
    #[test]
    fn the_published_qwen4_sparse_attention_shapes_and_types_are_admitted() {
        let shapes = qsa_shapes(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        let extents = shapes.map(|(_, _, columns, rows)| [columns, rows]);
        assert_eq!(extents, [[2048, 8192], [2048, 512], [2048, 512], [2048, 512], [2048, 128], [4096, 2048]]);
        assert!([12, 13, 14, 23].iter().all(|&k| kind(k, QsaMatrixRole::Q).is_ok()));
        assert!([8, 12, 13, 14, 23].iter().all(|&k| kind(k, QsaMatrixRole::Out).is_ok()));
        assert_eq!(kind(30, QsaMatrixRole::K), Ok(QsaMatrixKind::Bf16));
        assert_eq!(kind(30, QsaMatrixRole::V), Ok(QsaMatrixKind::Bf16));
    }
    /// A tensor's kind, shape and byte length, as a test states them.
    fn tensor_signature(kind: u32, shape: &[u64], bytes: u64) -> TensorSignature<'_> {
        TensorSignature { kind, shape, bytes }
    }
    #[test]
    fn descriptor_extent_and_tile_boundaries_fail_without_reads() {
        assert_eq!(descriptor(tensor_signature(30, &[2560, 128], 655360), QsaMatrixRole::IndexK, 2560, 128), Ok(()));
        assert_eq!(
            descriptor(tensor_signature(30, &[128, 2560], 655360), QsaMatrixRole::IndexK, 2560, 128),
            Err(E::Geometry)
        );
        assert_eq!(
            descriptor(tensor_signature(30, &[2560, 128], 655359), QsaMatrixRole::IndexK, 2560, 128),
            Err(E::Geometry)
        );
        assert_eq!(block_range(12224, 64, 12288), Ok(()));
        for (f, n) in [(0, 0), (0, 65), (12225, 64), (usize::MAX, 1)] {
            assert_eq!(block_range(f, n, 12288), Err(E::Range));
        }
    }
}
