//! Retained native-profile router matrix; no full-matrix cache or host GEMV.
use super::{BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, TensorRole};

const TILE_ROWS: usize = 64;

/// The router matrix of one layer: input columns and one row per expert.
#[derive(Clone, Copy)]
struct RouteShape {
    columns: usize,
    rows: usize,
}
impl RouteShape {
    fn of(d: leleka_cuda_driver::Dims) -> Self {
        Self { columns: d.n, rows: d.experts }
    }
}

pub(crate) struct MoeRouteWeights {
    binding: BindingIdentity,
    layer: u32,
    role: TensorRole,
}
impl MoeRouteWeights {
    pub(crate) fn matches(&self, binding: &BindingIdentity, layer: u32) -> bool {
        self.binding.matches(binding) && self.layer == layer
    }
}
pub(crate) struct MoeRouteWeightBlock {
    bytes: Box<[u8]>,
}
impl MoeRouteWeightBlock {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl ModelBinding {
    pub(crate) fn moe_route_weights(&self, layer: u32) -> InputResult<MoeRouteWeights> {
        if layer >= self.layer_count() {
            return Err(E::Range);
        }
        let dims = self.dims();
        let shape = RouteShape::of(dims);
        if self.expert_count() as usize != shape.rows || self.expert_used_count() as usize != dims.experts_used {
            return Err(E::Metadata);
        }
        let role = TensorRole::Layer { layer: u8::try_from(layer).map_err(|_| E::Range)?, role: LayerRole::FfnGateInp };
        let artifact = self.artifact.try_borrow().map_err(|_| E::Busy)?;
        if artifact.topology().embedding_length() as usize != shape.columns {
            return Err(E::Metadata);
        }
        let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
        validate_descriptor(shape, tensor.kind(), tensor.dimensions(), tensor.byte_length())?;
        Ok(MoeRouteWeights { binding: self.identity(), layer, role })
    }

    pub(crate) fn moe_route_matrix_block(
        &self,
        weights: &MoeRouteWeights,
        first: usize,
        count: usize,
    ) -> InputResult<MoeRouteWeightBlock> {
        if !weights.binding.matches(&self.identity()) {
            return Err(E::Metadata);
        }
        let shape = RouteShape::of(self.dims());
        if first != 0 || count != shape.rows {
            validate_range(shape, first, count)?;
        }
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let tensor = artifact.tensor(weights.role).map_err(|_| E::Geometry)?;
        validate_descriptor(shape, tensor.kind(), tensor.dimensions(), tensor.byte_length())?;
        let kind = tensor.kind();
        let bytes = read_bf16_rows(&mut artifact, weights.role, (first, count), (kind, shape.columns))?;
        Ok(MoeRouteWeightBlock { bytes: bytes.into_boxed_slice() })
    }
}

/// The rows as BF16 words, narrowed exactly when the file holds them in F32.
fn read_bf16_rows(
    artifact: &mut leleka_model_format::qwen4exp::Qwen4ExpArtifact,
    role: TensorRole,
    rows: (usize, usize),
    (kind, columns): (u32, usize),
) -> InputResult<Vec<u8>> {
    let bytes = read_route_rows(artifact, role, rows, columns * element_bytes(kind))?;
    let bytes = if kind == 0 { narrow_exactly(&bytes)? } else { bytes };
    validate_bf16(&bytes)?;
    Ok(bytes)
}

/// Exactly `count` router rows from `first`, streamed into one bounded allocation.
fn read_route_rows(
    artifact: &mut leleka_model_format::qwen4exp::Qwen4ExpArtifact,
    role: TensorRole,
    (first, count): (usize, usize),
    row_bytes: usize,
) -> InputResult<Vec<u8>> {
    let limit = count.checked_mul(row_bytes).ok_or(E::Geometry)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
    artifact
        .stream_rows(role, first as u64, count as u64, |chunk| {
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

/// Bytes of one element of a BF16 or F32 router matrix.
fn element_bytes(kind: u32) -> usize {
    if kind == 0 { 4 } else { 2 }
}
/// F32 words that are BF16 values, as BF16; a word BF16 cannot hold is refused.
pub(super) fn narrow_exactly(bytes: &[u8]) -> InputResult<Vec<u8>> {
    let mut narrowed = Vec::new();
    narrowed.try_reserve_exact(bytes.len() / 2).map_err(|_| E::Allocation)?;
    for word in bytes.as_chunks::<4>().0 {
        if word[0] != 0 || word[1] != 0 {
            return Err(E::UnsupportedKind);
        }
        narrowed.extend_from_slice(&word[2..]);
    }
    Ok(narrowed)
}
fn validate_descriptor(shape: RouteShape, kind: u32, dimensions: &[u64], bytes: u64) -> InputResult<()> {
    if kind != 30 && kind != 0 {
        return Err(E::UnsupportedKind);
    }
    let expected = shape.columns * shape.rows * element_bytes(kind);
    if dimensions != [shape.columns as u64, shape.rows as u64] || bytes != expected as u64 {
        return Err(E::Geometry);
    }
    Ok(())
}
fn validate_range(shape: RouteShape, first: usize, count: usize) -> InputResult<()> {
    if count == 0 || count > TILE_ROWS || first.checked_add(count).is_none_or(|end| end > shape.rows) {
        return Err(E::Range);
    }
    Ok(())
}
fn validate_bf16(bytes: &[u8]) -> InputResult<()> {
    if !bytes.len().is_multiple_of(2) {
        return Err(E::Geometry);
    }
    if bytes.as_chunks::<2>().0.iter().any(|pair| u16::from_le_bytes(*pair) & 0x7f80 == 0x7f80) {
        return Err(E::NonFinite);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn flash() -> RouteShape {
        RouteShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims())
    }
    #[test]
    fn router_matrix_descriptor_is_exact_retained_kind_shape_and_extent() {
        assert_eq!(validate_descriptor(flash(), 30, &[2560, 512], 2621440), Ok(()));
        for kind in [1, 14] {
            assert_eq!(validate_descriptor(flash(), kind, &[2560, 512], 2621440), Err(E::UnsupportedKind));
        }
        for (shape, bytes) in [([512, 2560], 2621440), ([2560, 511], 2621440), ([2560, 512], 2621439)] {
            assert_eq!(validate_descriptor(flash(), 30, &shape, bytes), Err(E::Geometry));
        }
    }
    #[test]
    fn the_published_qwen4_router_is_f32_that_narrows_exactly() {
        let q4 = RouteShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        assert_eq!(validate_descriptor(q4, 0, &[2048, 256], 2048 * 256 * 4), Ok(()));
        let words: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(narrow_exactly(&words), Ok(vec![0xc0, 0x3f, 0x00, 0xc0]));
        assert_eq!(narrow_exactly(&0x3f80_0001u32.to_le_bytes()), Err(E::UnsupportedKind));
    }
    #[test]
    fn router_matrix_tile_boundaries_refuse_without_allocation() {
        assert_eq!(validate_range(flash(), 448, 64), Ok(()));
        assert_eq!(validate_range(flash(), 511, 1), Ok(()));
        for (first, count) in [(0, 0), (0, 65), (449, 64), (512, 1), (usize::MAX, 1)] {
            assert_eq!(validate_range(flash(), first, count), Err(E::Range));
        }
    }
    #[test]
    fn router_matrix_raw_bf16_keeps_signed_zero_and_refuses_nonfinite() {
        for word in [0u16, 0x8000, 1, 0x3f80, 0x7f7f, 0xff7f] {
            assert_eq!(validate_bf16(&word.to_le_bytes()), Ok(()));
        }
        for word in [0x7f80u16, 0xff80, 0x7fc0, 0xff81] {
            assert_eq!(validate_bf16(&word.to_le_bytes()), Err(E::NonFinite));
        }
        assert_eq!(validate_bf16(&[0]), Err(E::Geometry));
    }
    #[test]
    fn router_descriptor_identity_is_not_numeric_layer_equality() {
        let binding = BindingIdentity::test_identity();
        let weights = MoeRouteWeights {
            binding: binding.clone(),
            layer: 3,
            role: TensorRole::Layer { layer: 3, role: LayerRole::FfnGateInp },
        };
        assert!(weights.matches(&binding, 3));
        assert!(!weights.matches(&binding, 4));
        assert!(!weights.matches(&BindingIdentity::test_identity(), 3));
    }
}
