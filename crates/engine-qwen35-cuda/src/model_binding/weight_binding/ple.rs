//! Retained layer-one PLE weights. Closed matrices may be read once in full;
//! compute still uses the original exact 64-row operations.
use super::{
    BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, Qwen4ExpArtifact, TensorRole,
    TensorSignature,
};
use leleka_cuda_driver::Dims;

mod nearest_f16;
use nearest_f16::nearest_f16;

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
/// The tensor of a PLE matrix and its rows; both have the hidden width as columns.
fn matrix(r: PleMatrixRole, d: Dims) -> (TensorRole, usize) {
    match r {
        PleMatrixRole::Key => (role(LayerRole::PleKey), d.hc_width()),
        PleMatrixRole::Value => (role(LayerRole::PleValue), d.n),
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
fn check_ple_topology(a: &Qwen4ExpArtifact, d: Dims) -> InputResult<()> {
    let t = a.topology();
    if t.ple_layers() != [1]
        || t.hc_count() as usize != d.hc
        || t.embedding_length() as usize != d.n
        || t.ple_conv_kernel() != 4
        || t.ple_ngram_size() != 3
    {
        return Err(E::Metadata);
    }
    Ok(())
}
fn admit_ple_matrices(a: &mut Qwen4ExpArtifact, d: Dims) -> InputResult<()> {
    for r in [PleMatrixRole::Key, PleMatrixRole::Value] {
        let (r, rows) = matrix(r, d);
        let tensor = a.tensor(r).map_err(|_| E::Geometry)?;
        let shape = [d.n as u64, rows as u64];
        descriptor(TensorSignature::of(tensor), bf16_matrix_signature(&shape, d.n * rows * 2))?;
    }
    Ok(())
}
/// Admits the norms and the convolution, and returns the convolution's ggml type: F16, or BF16.
fn admit_ple_norms(a: &mut Qwen4ExpArtifact, d: Dims) -> InputResult<u32> {
    let hc = d.hc_width();
    for r in [LayerRole::PleNormKey, LayerRole::PleNormQuery, LayerRole::PleNormConv] {
        let tensor = a.tensor(role(r)).map_err(|_| E::Geometry)?;
        let expected = TensorSignature { kind: 0, shape: &[hc as u64], bytes: (hc * 4) as u64 };
        descriptor(TensorSignature::of(tensor), expected)?;
    }
    let tensor = a.tensor(role(LayerRole::PleConv1d)).map_err(|_| E::Geometry)?;
    let kind = if tensor.kind() == 30 { 30 } else { 1 };
    let expected = TensorSignature { kind, shape: &[4, hc as u64], bytes: (hc * 4 * 2) as u64 };
    descriptor(TensorSignature::of(tensor), expected)?;
    Ok(kind)
}
fn admit_ple(a: &mut Qwen4ExpArtifact, d: Dims) -> InputResult<u32> {
    check_ple_topology(a, d)?;
    // Admit every descriptor before allocation or reading any payload.
    admit_ple_matrices(a, d)?;
    admit_ple_norms(a, d)
}
/// The convolution as the F16 words the kernel reads. A BF16 file is rounded to the nearest F16.
fn read_conv(a: &mut Qwen4ExpArtifact, d: Dims, kind: u32) -> InputResult<Box<[u16]>> {
    let hc = d.hc_width();
    let mut conv = Vec::new();
    conv.try_reserve_exact(hc * 4).map_err(|_| E::Allocation)?;
    let bytes = read_rows(a, role(LayerRole::PleConv1d), 0, hc, hc * 8)?;
    for bits in bytes.as_chunks::<2>().0 {
        let word = u16::from_le_bytes(*bits);
        let h = if kind == 30 { nearest_f16(word).ok_or(E::NonFinite)? } else { word };
        if !leleka_quant_core::f16_bits_to_f32(h).is_finite() {
            return Err(E::NonFinite);
        }
        conv.push(h);
    }
    Ok(conv.into_boxed_slice())
}
impl ModelBinding {
    pub(crate) fn ple_weights(&self) -> InputResult<PleWeights> {
        let dims = self.dims();
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let conv_kind = admit_ple(&mut a, dims)?;
        let norm_key = norm(&mut a, LayerRole::PleNormKey, dims.hc_width())?;
        let norm_query = norm(&mut a, LayerRole::PleNormQuery, dims.hc_width())?;
        let norm_conv = norm(&mut a, LayerRole::PleNormConv, dims.hc_width())?;
        let conv = read_conv(&mut a, dims, conv_kind)?;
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
        let (r, rows) = matrix(r, self.dims());
        range(first, count, rows)?;
        self.ple_matrix_span(weights, r, RowSpan { first, count }, rows)
    }
    pub(crate) fn ple_matrix_full(&self, weights: &PleWeights, r: PleMatrixRole) -> InputResult<PleWeightBlock> {
        if !weights.matches(&self.identity()) {
            return Err(E::Geometry);
        }
        let (r, rows) = matrix(r, self.dims());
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
        let n = self.dims().n;
        descriptor(TensorSignature::of(d), bf16_matrix_signature(&[n as u64, rows as u64], n * rows * 2))?;
        let values = read_rows(&mut a, r, first, count, n * 2 * count)?;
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
fn norm(a: &mut Qwen4ExpArtifact, r: LayerRole, width: usize) -> InputResult<Box<[f32]>> {
    let bytes = read(a, role(r), 0, width * 4)?;
    let mut out = Vec::new();
    out.try_reserve_exact(width).map_err(|_| E::Allocation)?;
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
