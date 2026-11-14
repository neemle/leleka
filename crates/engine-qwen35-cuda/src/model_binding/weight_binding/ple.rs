//! Retained layer-one PLE weights. Closed matrices may be read once in full;
//! compute still uses the original exact 64-row operations.
use super::{
    BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, Qwen4ExpArtifact, TensorRole,
    TensorSignature,
};

const N: usize = 2560;
const HC: usize = 4 * N;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PleMatrixRole {
    Key,
    Value,
}
pub(crate) struct PleWeights {
    binding: BindingIdentity,
    norm_key: Box<[f32]>,
    norm_query: Box<[f32]>,
    norm_conv: Box<[f32]>,
    conv: Box<[u16]>,
}
impl PleWeights {
    pub(crate) fn matches(&self, identity: &BindingIdentity) -> bool {
        self.binding.matches(identity)
    }
    pub(crate) fn norm_key(&self) -> &[f32] {
        &self.norm_key
    }
    pub(crate) fn norm_query(&self) -> &[f32] {
        &self.norm_query
    }
    pub(crate) fn norm_conv(&self) -> &[f32] {
        &self.norm_conv
    }
    pub(crate) fn conv(&self) -> &[u16] {
        &self.conv
    }
}
pub(crate) struct PleWeightBlock {
    bytes: Box<[u8]>,
    rows: usize,
}
impl PleWeightBlock {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
}
fn role(role: LayerRole) -> TensorRole {
    TensorRole::Layer { layer: 1, role }
}
fn matrix(r: PleMatrixRole) -> (TensorRole, usize) {
    match r {
        PleMatrixRole::Key => (role(LayerRole::PleKey), HC),
        PleMatrixRole::Value => (role(LayerRole::PleValue), N),
    }
}
fn descriptor(actual: TensorSignature<'_>, expected: TensorSignature<'_>) -> InputResult<()> {
    if actual.kind != expected.kind {
        return Err(E::UnsupportedKind);
    }
    if actual.shape != expected.shape || actual.bytes != expected.bytes {
        return Err(E::Geometry);
    }
    Ok(())
}
/// The rows `[first, first + count)` of a matrix.
#[derive(Clone, Copy)]
struct RowSpan {
    first: usize,
    count: usize,
}
/// The BF16 matrix a PLE key or value matrix must be: kind 30, the given shape and byte length.
fn bf16_matrix_signature(shape: &[u64], bytes: usize) -> TensorSignature<'_> {
    TensorSignature { kind: 30, shape, bytes: bytes as u64 }
}
fn range(first: usize, count: usize, rows: usize) -> InputResult<()> {
    if count == 0 || count > 64 || first.checked_add(count).is_none_or(|end| end > rows) {
        return Err(E::Range);
    }
    Ok(())
}
fn check_ple_topology(a: &Qwen4ExpArtifact) -> InputResult<()> {
    let t = a.topology();
    if t.ple_layers() != [1]
        || t.hc_count() != 4
        || t.embedding_length() != N as u32
        || t.ple_conv_kernel() != 4
        || t.ple_ngram_size() != 3
    {
        return Err(E::Metadata);
    }
    Ok(())
}
fn admit_ple_matrices(a: &mut Qwen4ExpArtifact) -> InputResult<()> {
    for r in [PleMatrixRole::Key, PleMatrixRole::Value] {
        let (r, rows) = matrix(r);
        let d = a.tensor(r).map_err(|_| E::Geometry)?;
        descriptor(TensorSignature::of(d), bf16_matrix_signature(&[N as u64, rows as u64], N * rows * 2))?;
    }
    Ok(())
}
fn admit_ple_norms(a: &mut Qwen4ExpArtifact) -> InputResult<()> {
    for r in [LayerRole::PleNormKey, LayerRole::PleNormQuery, LayerRole::PleNormConv] {
        let d = a.tensor(role(r)).map_err(|_| E::Geometry)?;
        descriptor(TensorSignature::of(d), TensorSignature { kind: 0, shape: &[HC as u64], bytes: (HC * 4) as u64 })?;
    }
    let d = a.tensor(role(LayerRole::PleConv1d)).map_err(|_| E::Geometry)?;
    descriptor(TensorSignature::of(d), TensorSignature { kind: 1, shape: &[4, HC as u64], bytes: (HC * 4 * 2) as u64 })
}
fn admit_ple(a: &mut Qwen4ExpArtifact) -> InputResult<()> {
    check_ple_topology(a)?;
    // Admit every descriptor before allocation or reading any payload.
    admit_ple_matrices(a)?;
    admit_ple_norms(a)
}
fn read_conv(a: &mut Qwen4ExpArtifact) -> InputResult<Box<[u16]>> {
    let mut conv = Vec::new();
    conv.try_reserve_exact(HC * 4).map_err(|_| E::Allocation)?;
    let bytes = read_rows(a, role(LayerRole::PleConv1d), 0, HC, HC * 8)?;
    for bits in bytes.as_chunks::<2>().0 {
        let h = u16::from_le_bytes(*bits);
        if !leleka_quant_core::f16_bits_to_f32(h).is_finite() {
            return Err(E::NonFinite);
        }
        conv.push(h);
    }
    Ok(conv.into_boxed_slice())
}
impl ModelBinding {
    pub(crate) fn ple_weights(&self) -> InputResult<PleWeights> {
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        admit_ple(&mut a)?;
        let norm_key = norm(&mut a, LayerRole::PleNormKey)?;
        let norm_query = norm(&mut a, LayerRole::PleNormQuery)?;
        let norm_conv = norm(&mut a, LayerRole::PleNormConv)?;
        let conv = read_conv(&mut a)?;
        Ok(PleWeights { binding: self.identity(), norm_key, norm_query, norm_conv, conv })
    }
    pub(crate) fn ple_matrix_block(
        &self,
        weights: &PleWeights,
        r: PleMatrixRole,
        first: usize,
        count: usize,
    ) -> InputResult<PleWeightBlock> {
        if !weights.matches(&self.identity()) {
            return Err(E::Geometry);
        }
        let (r, rows) = matrix(r);
        range(first, count, rows)?;
        self.ple_matrix_span(weights, r, RowSpan { first, count }, rows)
    }
    pub(crate) fn ple_matrix_full(&self, weights: &PleWeights, r: PleMatrixRole) -> InputResult<PleWeightBlock> {
        if !weights.matches(&self.identity()) {
            return Err(E::Geometry);
        }
        let (r, rows) = matrix(r);
        self.ple_matrix_span(weights, r, RowSpan { first: 0, count: rows }, rows)
    }
    fn ple_matrix_span(
        &self,
        weights: &PleWeights,
        r: TensorRole,
        span: RowSpan,
        rows: usize,
    ) -> InputResult<PleWeightBlock> {
        let RowSpan { first, count } = span;
        if !weights.matches(&self.identity()) {
            return Err(E::Geometry);
        }
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let d = a.tensor(r).map_err(|_| E::Geometry)?;
        descriptor(TensorSignature::of(d), bf16_matrix_signature(&[N as u64, rows as u64], N * rows * 2))?;
        let values = read_rows(&mut a, r, first, count, N * 2 * count)?;
        for bits in values.as_chunks::<2>().0 {
            if !f32::from_bits(u32::from(u16::from_le_bytes(*bits)) << 16).is_finite() {
                return Err(E::NonFinite);
            }
        }
        Ok(PleWeightBlock { bytes: values.into_boxed_slice(), rows: count })
    }
    pub(crate) fn validate_ple_sources(&self) -> InputResult<()> {
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let mut checked = [false; 2];
        for r in [
            LayerRole::PleKey,
            LayerRole::PleValue,
            LayerRole::PleNormKey,
            LayerRole::PleNormQuery,
            LayerRole::PleNormConv,
            LayerRole::PleConv1d,
        ] {
            let r = role(r);
            let shard = usize::from(a.tensor(r).map_err(|_| E::Geometry)?.shard());
            let done = checked.get_mut(shard).ok_or(E::Geometry)?;
            if !*done {
                a.validate_tensor_source(r).map_err(|_| E::Read)?;
                *done = true;
            }
        }
        Ok(())
    }
}
fn read_rows(
    a: &mut Qwen4ExpArtifact,
    r: TensorRole,
    first: usize,
    count: usize,
    limit: usize,
) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    a.stream_rows(r, first as u64, count as u64, |chunk| {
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
fn read(a: &mut Qwen4ExpArtifact, r: TensorRole, row: u64, limit: usize) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    a.stream_row(r, row, |chunk| {
        if chunk.len() > 65536 || bytes.len().checked_add(chunk.len()).is_none_or(|end| end > limit) {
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
fn norm(a: &mut Qwen4ExpArtifact, r: LayerRole) -> InputResult<Box<[f32]>> {
    let bytes = read(a, role(r), 0, HC * 4)?;
    let mut out = Vec::new();
    out.try_reserve_exact(HC).map_err(|_| E::Allocation)?;
    for word in bytes.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*word);
        if !value.is_finite() {
            return Err(E::NonFinite);
        }
        out.push(value);
    }
    Ok(out.into_boxed_slice())
}
#[cfg(test)]
mod tests {
    use super::*;
    /// A tensor's kind, shape and byte length, as a test states them.
    fn tensor_signature(kind: u32, shape: &[u64], bytes: u64) -> TensorSignature<'_> {
        TensorSignature { kind, shape, bytes }
    }
    #[test]
    fn ple_inventory_requires_original_formats_and_geometry() {
        assert_eq!(
            descriptor(
                tensor_signature(30, &[2560, 10240], 52_428_800),
                tensor_signature(30, &[2560, 10240], 52_428_800)
            ),
            Ok(())
        );
        assert_eq!(
            descriptor(
                tensor_signature(0, &[2560, 10240], 104_857_600),
                tensor_signature(30, &[2560, 10240], 52_428_800)
            ),
            Err(E::UnsupportedKind)
        );
        assert_eq!(
            descriptor(tensor_signature(1, &[10240, 4], 81920), tensor_signature(1, &[4, 10240], 81920)),
            Err(E::Geometry)
        );
    }
    #[test]
    fn ple_blocks_refuse_zero_large_overflow_and_end_before_read() {
        assert_eq!(range(2496, 64, 2560), Ok(()));
        for (first, count) in [(0, 0), (0, 65), (2497, 64), (usize::MAX, 1)] {
            assert_eq!(range(first, count, 2560), Err(E::Range));
        }
    }
}
