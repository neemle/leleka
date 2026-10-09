//! Retained native-profile router matrix; no full-matrix cache or host GEMV.
use super::{
    BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, TensorRole,
};

const COLUMNS: usize = 2560;
const ROWS: usize = 512;
const ROW_BYTES: usize = COLUMNS * 2;
const TILE_ROWS: usize = 64;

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
        if self.expert_count() != ROWS as u32 || self.expert_used_count() != 10 {
            return Err(E::Metadata);
        }
        let role = TensorRole::Layer {
            layer: u8::try_from(layer).map_err(|_| E::Range)?,
            role: LayerRole::FfnGateInp,
        };
        let artifact = self.artifact.try_borrow().map_err(|_| E::Busy)?;
        if artifact.topology().embedding_length() != COLUMNS as u32 {
            return Err(E::Metadata);
        }
        let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
        validate_descriptor(tensor.kind(), tensor.dimensions(), tensor.byte_length())?;
        Ok(MoeRouteWeights {
            binding: self.identity(),
            layer,
            role,
        })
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
        validate_range(first, count)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let tensor = artifact.tensor(weights.role).map_err(|_| E::Geometry)?;
        validate_descriptor(tensor.kind(), tensor.dimensions(), tensor.byte_length())?;
        let limit = count.checked_mul(ROW_BYTES).ok_or(E::Geometry)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
        for row in first..first + count {
            let start = bytes.len();
            artifact
                .stream_row(weights.role, row as u64, |chunk| {
                    if bytes
                        .len()
                        .checked_add(chunk.len())
                        .is_none_or(|end| end > start + ROW_BYTES)
                    {
                        return Err(std::io::ErrorKind::InvalidData.into());
                    }
                    bytes.extend_from_slice(chunk);
                    Ok(())
                })
                .map_err(|_| E::Read)?;
            if bytes.len() != start + ROW_BYTES {
                return Err(E::Read);
            }
        }
        validate_bf16(&bytes)?;
        Ok(MoeRouteWeightBlock {
            bytes: bytes.into_boxed_slice(),
        })
    }
}

fn validate_descriptor(kind: u32, dimensions: &[u64], bytes: u64) -> InputResult<()> {
    if kind != 30 {
        return Err(E::UnsupportedKind);
    }
    if dimensions != [COLUMNS as u64, ROWS as u64] || bytes != (ROW_BYTES * ROWS) as u64 {
        return Err(E::Geometry);
    }
    Ok(())
}
fn validate_range(first: usize, count: usize) -> InputResult<()> {
    if count == 0 || count > TILE_ROWS || first.checked_add(count).is_none_or(|end| end > ROWS) {
        return Err(E::Range);
    }
    Ok(())
}
fn validate_bf16(bytes: &[u8]) -> InputResult<()> {
    if !bytes.len().is_multiple_of(2) {
        return Err(E::Geometry);
    }
    if bytes
        .as_chunks::<2>()
        .0
        .iter()
        .any(|pair| u16::from_le_bytes(*pair) & 0x7f80 == 0x7f80)
    {
        return Err(E::NonFinite);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn router_matrix_descriptor_is_exact_retained_kind_shape_and_extent() {
        assert_eq!(validate_descriptor(30, &[2560, 512], 2621440), Ok(()));
        for kind in [0, 1, 14] {
            assert_eq!(
                validate_descriptor(kind, &[2560, 512], 2621440),
                Err(E::UnsupportedKind)
            );
        }
        for (shape, bytes) in [
            ([512, 2560], 2621440),
            ([2560, 511], 2621440),
            ([2560, 512], 2621439),
        ] {
            assert_eq!(validate_descriptor(30, &shape, bytes), Err(E::Geometry));
        }
    }
    #[test]
    fn router_matrix_tile_boundaries_refuse_without_allocation() {
        assert_eq!(validate_range(448, 64), Ok(()));
        assert_eq!(validate_range(511, 1), Ok(()));
        for (first, count) in [(0, 0), (0, 65), (449, 64), (512, 1), (usize::MAX, 1)] {
            assert_eq!(validate_range(first, count), Err(E::Range));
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
            role: TensorRole::Layer {
                layer: 3,
                role: LayerRole::FfnGateInp,
            },
        };
        assert!(weights.matches(&binding, 3));
        assert!(!weights.matches(&binding, 4));
        assert!(!weights.matches(&BindingIdentity::test_identity(), 3));
    }
}
