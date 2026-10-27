//! Retained layer-one PLE weights. Closed matrices may be read once in full;
//! compute still uses the original exact 64-row operations.
use super::{
    BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding,
    Qwen4ExpArtifact, TensorRole,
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
fn descriptor(
    kind: u32,
    shape: &[u64],
    bytes: u64,
    expected_kind: u32,
    expected_shape: &[u64],
    expected_bytes: usize,
) -> InputResult<()> {
    if kind != expected_kind {
        return Err(E::UnsupportedKind);
    }
    if shape != expected_shape || bytes != expected_bytes as u64 {
        return Err(E::Geometry);
    }
    Ok(())
}
fn range(first: usize, count: usize, rows: usize) -> InputResult<()> {
    if count == 0 || count > 64 || first.checked_add(count).is_none_or(|end| end > rows) {
        return Err(E::Range);
    }
    Ok(())
}
impl ModelBinding {
    pub(crate) fn ple_weights(&self) -> InputResult<PleWeights> {
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let t = a.topology();
        if t.ple_layers() != [1]
            || t.hc_count() != 4
            || t.embedding_length() != N as u32
            || t.ple_conv_kernel() != 4
            || t.ple_ngram_size() != 3
        {
            return Err(E::Metadata);
        }
        // Admit every descriptor before allocation or reading any payload.
        for r in [PleMatrixRole::Key, PleMatrixRole::Value] {
            let (r, rows) = matrix(r);
            let d = a.tensor(r).map_err(|_| E::Geometry)?;
            descriptor(
                d.kind(),
                d.dimensions(),
                d.byte_length(),
                30,
                &[N as u64, rows as u64],
                N * rows * 2,
            )?;
        }
        for r in [
            LayerRole::PleNormKey,
            LayerRole::PleNormQuery,
            LayerRole::PleNormConv,
        ] {
            let d = a.tensor(role(r)).map_err(|_| E::Geometry)?;
            descriptor(
                d.kind(),
                d.dimensions(),
                d.byte_length(),
                0,
                &[HC as u64],
                HC * 4,
            )?;
        }
        let d = a
            .tensor(role(LayerRole::PleConv1d))
            .map_err(|_| E::Geometry)?;
        descriptor(
            d.kind(),
            d.dimensions(),
            d.byte_length(),
            1,
            &[4, HC as u64],
            HC * 4 * 2,
        )?;
        let norm_key = norm(&mut a, LayerRole::PleNormKey)?;
        let norm_query = norm(&mut a, LayerRole::PleNormQuery)?;
        let norm_conv = norm(&mut a, LayerRole::PleNormConv)?;
        let mut conv = Vec::new();
        conv.try_reserve_exact(HC * 4).map_err(|_| E::Allocation)?;
        let bytes = read_rows(&mut a, role(LayerRole::PleConv1d), 0, HC, HC * 8)?;
        for bits in bytes.as_chunks::<2>().0 {
            let h = u16::from_le_bytes(*bits);
            if !leleka_quant_core::f16_bits_to_f32(h).is_finite() {
                return Err(E::NonFinite);
            }
            conv.push(h);
        }
        Ok(PleWeights {
            binding: self.identity(),
            norm_key,
            norm_query,
            norm_conv,
            conv: conv.into_boxed_slice(),
        })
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
        self.ple_matrix_span(weights, r, first, count, rows)
    }
    pub(crate) fn ple_matrix_full(
        &self,
        weights: &PleWeights,
        r: PleMatrixRole,
    ) -> InputResult<PleWeightBlock> {
        if !weights.matches(&self.identity()) {
            return Err(E::Geometry);
        }
        let (r, rows) = matrix(r);
        self.ple_matrix_span(weights, r, 0, rows, rows)
    }
    fn ple_matrix_span(
        &self,
        weights: &PleWeights,
        r: TensorRole,
        first: usize,
        count: usize,
        rows: usize,
    ) -> InputResult<PleWeightBlock> {
        if !weights.matches(&self.identity()) {
            return Err(E::Geometry);
        }
        let mut a = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let d = a.tensor(r).map_err(|_| E::Geometry)?;
        descriptor(
            d.kind(),
            d.dimensions(),
            d.byte_length(),
            30,
            &[N as u64, rows as u64],
            N * rows * 2,
        )?;
        let values = read_rows(&mut a, r, first, count, N * 2 * count)?;
        for bits in values.as_chunks::<2>().0 {
            if !f32::from_bits(u32::from(u16::from_le_bytes(*bits)) << 16).is_finite() {
                return Err(E::NonFinite);
            }
        }
        Ok(PleWeightBlock {
            bytes: values.into_boxed_slice(),
            rows: count,
        })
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
fn read(a: &mut Qwen4ExpArtifact, r: TensorRole, row: u64, limit: usize) -> InputResult<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    a.stream_row(r, row, |chunk| {
        if chunk.len() > 65536
            || bytes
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
    #[test]
    fn ple_inventory_requires_original_formats_and_geometry() {
        assert_eq!(
            descriptor(
                30,
                &[2560, 10240],
                52_428_800,
                30,
                &[2560, 10240],
                52_428_800
            ),
            Ok(())
        );
        assert_eq!(
            descriptor(
                0,
                &[2560, 10240],
                104_857_600,
                30,
                &[2560, 10240],
                52_428_800
            ),
            Err(E::UnsupportedKind)
        );
        assert_eq!(
            descriptor(1, &[10240, 4], 81920, 1, &[4, 10240], 81920),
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
