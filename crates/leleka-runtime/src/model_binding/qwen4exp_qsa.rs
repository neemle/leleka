//! Closed QSA descriptors and bounded rows from the retained verified artifact.
use super::{
    BindingIdentity, BoundLayerKind, InputBindingError as E, InputResult, LayerRole, ModelBinding,
    Qwen4ExpArtifact, TensorRole,
};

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
        super::decode::row_bytes(m.kind, m.columns)?
            .checked_mul(m.rows)
            .ok_or(E::Geometry)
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
fn kind(value: u32, role: QsaMatrixRole) -> InputResult<QsaMatrixKind> {
    let permitted = match role {
        QsaMatrixRole::Q => matches!(value, 12 | 13 | 14 | 23),
        QsaMatrixRole::K => matches!(value, 14 | 23),
        QsaMatrixRole::V => matches!(value, 13 | 14),
        QsaMatrixRole::IndexQ | QsaMatrixRole::IndexK => value == 30,
        QsaMatrixRole::Out => matches!(value, 12 | 14),
    };
    if !permitted {
        return Err(E::UnsupportedKind);
    }
    Ok(match value {
        30 => QsaMatrixKind::Bf16,
        12 => QsaMatrixKind::Q4K,
        13 => QsaMatrixKind::Q5K,
        14 => QsaMatrixKind::Q6K,
        23 => QsaMatrixKind::Iq4Xs,
        _ => return Err(E::UnsupportedKind),
    })
}
fn descriptor(
    value: u32,
    shape: &[u64],
    bytes: u64,
    role: QsaMatrixRole,
    columns: usize,
    rows: usize,
) -> InputResult<()> {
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
impl ModelBinding {
    pub(crate) fn qsa_weights(&self, layer: u32) -> InputResult<QsaWeights> {
        let bound = self.ordered_layers().get(layer as usize).ok_or(E::Range)?;
        if bound.kind() != BoundLayerKind::Qsa || layer % 4 != 3 {
            return Err(E::Geometry);
        }
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let t = a.topology();
        if (
            t.block_count(),
            t.embedding_length(),
            t.attention_head_count(),
            t.attention_head_count_kv(),
            t.attention_key_length(),
            t.attention_value_length(),
            t.rope_dimension_count(),
            t.indexer_head_count(),
            t.indexer_key_length(),
            t.indexer_top_k(),
            t.context_length(),
        ) != (48, 2560, 24, 2, 256, 256, 64, 4, 128, 2048, 262144)
            || t.rope_frequency_base() != 10_000_000.0
            || !t.rms_epsilon().is_finite()
            || (t.rms_epsilon() - 1.0e-6).abs() > 1.0e-12
        {
            return Err(E::Metadata);
        }
        let layer8 = u8::try_from(layer).map_err(|_| E::Range)?;
        let role = |role| TensorRole::Layer {
            layer: layer8,
            role,
        };
        let definitions = [
            (QsaMatrixRole::Q, LayerRole::AttnQ, 2560, 12288),
            (QsaMatrixRole::K, LayerRole::AttnK, 2560, 512),
            (QsaMatrixRole::V, LayerRole::AttnV, 2560, 512),
            (QsaMatrixRole::IndexQ, LayerRole::IndexerQProj, 2560, 512),
            (QsaMatrixRole::IndexK, LayerRole::IndexerKProj, 2560, 128),
            (QsaMatrixRole::Out, LayerRole::AttnOutput, 6144, 2560),
        ];
        let mut matrices = [Matrix {
            role: role(LayerRole::AttnQ),
            kind: 0,
            columns: 0,
            rows: 0,
        }; 6];
        for (r, l, c, n) in definitions {
            let tensor = a.tensor(role(l)).map_err(|_| E::Geometry)?;
            descriptor(
                tensor.kind(),
                tensor.dimensions(),
                tensor.byte_length(),
                r,
                c,
                n,
            )?;
            matrices[index(r)] = Matrix {
                role: role(l),
                kind: tensor.kind(),
                columns: c,
                rows: n,
            };
        }
        let norms = [
            (LayerRole::AttnQNorm, 256),
            (LayerRole::AttnKNorm, 256),
            (LayerRole::IndexerQNorm, 128),
            (LayerRole::IndexerKNorm, 128),
        ];
        for (r, n) in norms {
            let tensor = a.tensor(role(r)).map_err(|_| E::Geometry)?;
            if tensor.kind() != 0
                || tensor.dimensions() != [n as u64]
                || tensor.byte_length() != n as u64 * 4
            {
                return Err(E::Geometry);
            }
        }
        let q = read_norm(&mut a, role(norms[0].0), 256)?;
        let k = read_norm(&mut a, role(norms[1].0), 256)?;
        let iq = read_norm(&mut a, role(norms[2].0), 128)?;
        let ik = read_norm(&mut a, role(norms[3].0), 128)?;
        Ok(QsaWeights {
            binding: self.identity(),
            layer,
            matrices,
            norms: [q, k, iq, ik],
        })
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
        let tensor = a.tensor(m.role).map_err(|_| E::Geometry)?;
        if tensor.kind() != m.kind {
            return Err(E::Geometry);
        }
        descriptor(
            tensor.kind(),
            tensor.dimensions(),
            tensor.byte_length(),
            role,
            m.columns,
            m.rows,
        )?;
        let row = super::decode::row_bytes(m.kind, m.columns)?;
        let limit = row.checked_mul(count).ok_or(E::Geometry)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
        a.stream_rows(m.role, first as u64, count as u64, |chunk| {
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
        for packed in bytes.chunks_exact(row) {
            let _finite = super::decode::row(m.kind, packed, m.columns)?;
        }
        Ok(QsaWeightBlock {
            kind: kind(m.kind, role)?,
            columns: m.columns,
            rows: count,
            bytes: bytes.into_boxed_slice(),
        })
    }
}
fn block_range(first: usize, count: usize, rows: usize) -> InputResult<()> {
    if count == 0 || count > 64 || first.checked_add(count).is_none_or(|n| n > rows) {
        return Err(E::Range);
    }
    Ok(())
}
fn read_row(
    a: &mut Qwen4ExpArtifact,
    role: TensorRole,
    row: u64,
    limit: usize,
) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    a.stream_row(role, row, |chunk| {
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
    #[test]
    fn descriptor_extent_and_tile_boundaries_fail_without_reads() {
        assert_eq!(
            descriptor(30, &[2560, 128], 655360, QsaMatrixRole::IndexK, 2560, 128),
            Ok(())
        );
        assert_eq!(
            descriptor(30, &[128, 2560], 655360, QsaMatrixRole::IndexK, 2560, 128),
            Err(E::Geometry)
        );
        assert_eq!(
            descriptor(30, &[2560, 128], 655359, QsaMatrixRole::IndexK, 2560, 128),
            Err(E::Geometry)
        );
        assert_eq!(block_range(12224, 64, 12288), Ok(()));
        for (f, n) in [(0, 0), (0, 65), (12225, 64), (usize::MAX, 1)] {
            assert_eq!(block_range(f, n, 12288), Err(E::Range));
        }
    }
}
