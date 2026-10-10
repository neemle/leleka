//! Selected packed MoE rows from the original verified artifact owners.
use super::{
    BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, TensorRole,
};

const N: usize = 2560;
const FF: usize = 640;
const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const TILE: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MoeMatrixRole {
    Gate,
    Up,
    Down,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MoeExpertSelection {
    Routed { slot: usize },
    Shared,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MoeMatrixKind {
    Iq3Xxs,
    Iq3S,
    Iq2S,
    RoutedIq4Xs,
    RoutedIq4Nl,
    Q2_0,
    Q4K,
    Q5K,
    Q6K,
    DenseIq4Xs,
    Q8_0,
    DenseIq4Nl,
}
#[derive(Clone, Copy)]
struct Matrix {
    role: TensorRole,
    kind: MoeMatrixKind,
    raw_kind: u32,
    columns: usize,
    rows: usize,
    row_bytes: usize,
}
pub(crate) struct MoeExpertWeights {
    binding: BindingIdentity,
    layer: u32,
    selected: [u32; SELECTED],
    routed: [Matrix; 3],
    shared: [Matrix; 3],
}
impl MoeExpertWeights {
    pub(crate) fn matches(&self, binding: &BindingIdentity, layer: u32) -> bool {
        self.binding.matches(binding) && self.layer == layer
    }
    fn matrix(&self, selection: MoeExpertSelection, role: MoeMatrixRole) -> InputResult<Matrix> {
        match selection {
            MoeExpertSelection::Routed { slot } if slot < SELECTED => Ok(self.routed[index(role)]),
            MoeExpertSelection::Routed { .. } => Err(E::Range),
            MoeExpertSelection::Shared => Ok(self.shared[index(role)]),
        }
    }
    pub(crate) fn shape(
        &self,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> InputResult<(usize, usize)> {
        let m = self.matrix(selection, role)?;
        Ok((m.columns, m.rows))
    }
    pub(crate) fn kind(
        &self,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> InputResult<MoeMatrixKind> {
        Ok(self.matrix(selection, role)?.kind)
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct MoeWeightDescriptor {
    pub(crate) layer: u32,
    pub(crate) expert: Option<u32>,
    pub(crate) role: u8,
    pub(crate) raw_kind: u32,
    pub(crate) columns: usize,
    pub(crate) rows: usize,
    pub(crate) bytes: usize,
}
pub(crate) struct MoeExpertBlock {
    kind: MoeMatrixKind,
    columns: usize,
    rows: usize,
    bytes: Box<[u8]>,
}
impl MoeExpertBlock {
    pub(crate) fn kind(&self) -> MoeMatrixKind {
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
fn index(role: MoeMatrixRole) -> usize {
    match role {
        MoeMatrixRole::Gate => 0,
        MoeMatrixRole::Up => 1,
        MoeMatrixRole::Down => 2,
    }
}
fn matrix_kind(raw: u32, routed: bool, down: bool) -> InputResult<MoeMatrixKind> {
    use MoeMatrixKind as K;
    Ok(match (routed, down, raw) {
        (true, false, 18) => K::Iq3Xxs,
        (true, false, 21) => K::Iq3S,
        (true, false, 22) => K::Iq2S,
        (true, false, 23) => K::RoutedIq4Xs,
        (true, true, 20) => K::RoutedIq4Nl,
        (true, true, 42) => K::Q2_0,
        (false, false, 12) => K::Q4K,
        (false, false, 13) => K::Q5K,
        (false, false, 14) => K::Q6K,
        (false, false, 23) => K::DenseIq4Xs,
        (false, true, 8) => K::Q8_0,
        (false, true, 20) => K::DenseIq4Nl,
        _ => return Err(E::UnsupportedKind),
    })
}
fn descriptor(
    raw: u32,
    dimensions: &[u64],
    bytes: u64,
    routed: bool,
    down: bool,
) -> InputResult<(MoeMatrixKind, usize)> {
    let kind = matrix_kind(raw, routed, down)?;
    let (columns, rows) = if down { (FF, N) } else { (N, FF) };
    let expected = [columns as u64, rows as u64, EXPERTS as u64];
    if dimensions != &expected[..if routed { 3 } else { 2 }] {
        return Err(E::Geometry);
    }
    let row_bytes = super::decode::row_bytes(raw, columns)?;
    let extent = row_bytes
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(if routed { EXPERTS } else { 1 }))
        .ok_or(E::Geometry)?;
    if bytes != extent as u64 {
        return Err(E::Geometry);
    }
    Ok((kind, row_bytes))
}
fn validate_selected(ids: &[u32; SELECTED]) -> InputResult<()> {
    let mut seen = [false; EXPERTS];
    for id in ids {
        let index = usize::try_from(*id).map_err(|_| E::Range)?;
        if index >= EXPERTS || seen[index] {
            return Err(E::Range);
        }
        seen[index] = true;
    }
    Ok(())
}
fn validate_range(first: usize, count: usize, rows: usize) -> InputResult<()> {
    let complete = first == 0 && count == rows && [FF, N].contains(&rows);
    if count == 0
        || (count > TILE && !complete)
        || first.checked_add(count).is_none_or(|end| end > rows)
    {
        return Err(E::Range);
    }
    Ok(())
}
impl ModelBinding {
    pub(crate) fn moe_expert_weights(
        &self,
        layer: u32,
        selected: [u32; SELECTED],
    ) -> InputResult<MoeExpertWeights> {
        validate_selected(&selected)?;
        if layer >= self.layer_count() {
            return Err(E::Range);
        }
        let layer_index = u8::try_from(layer).map_err(|_| E::Range)?;
        let artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let t = artifact.topology();
        if t.embedding_length() != N as u32
            || t.expert_count() != EXPERTS as u32
            || t.expert_used_count() != SELECTED as u32
            || t.expert_feed_forward_length() != FF as u32
            || t.expert_shared_feed_forward_length() != FF as u32
        {
            return Err(E::Metadata);
        }
        let make = |role: LayerRole, routed: bool, down: bool| -> InputResult<Matrix> {
            let role = TensorRole::Layer {
                layer: layer_index,
                role,
            };
            let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
            if tensor.shard() != 0 {
                return Err(E::Geometry);
            }
            let (kind, row_bytes) = descriptor(
                tensor.kind(),
                tensor.dimensions(),
                tensor.byte_length(),
                routed,
                down,
            )?;
            let (columns, rows) = if down { (FF, N) } else { (N, FF) };
            Ok(Matrix {
                role,
                kind,
                raw_kind: tensor.kind(),
                columns,
                rows,
                row_bytes,
            })
        };
        let routed = [
            make(LayerRole::FfnGateExperts, true, false)?,
            make(LayerRole::FfnUpExperts, true, false)?,
            make(LayerRole::FfnDownExperts, true, true)?,
        ];
        let shared = [
            make(LayerRole::FfnGateShared, false, false)?,
            make(LayerRole::FfnUpShared, false, false)?,
            make(LayerRole::FfnDownShared, false, true)?,
        ];
        let role = TensorRole::Layer {
            layer: layer_index,
            role: LayerRole::FfnGateInpShared,
        };
        let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
        if tensor.kind() != 30
            || tensor.shard() != 0
            || tensor.dimensions() != [N as u64]
            || tensor.byte_length() != (N * 2) as u64
        {
            return Err(E::Geometry);
        }
        Ok(MoeExpertWeights {
            binding: self.identity(),
            layer,
            selected,
            routed,
            shared,
        })
    }
    pub(crate) fn moe_weight_descriptor(
        &self,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> InputResult<MoeWeightDescriptor> {
        if !weights.matches(&self.identity(), weights.layer) {
            return Err(E::Metadata);
        }
        let matrix = weights.matrix(selection, role)?;
        let expert = match selection {
            MoeExpertSelection::Routed { slot } => Some(weights.selected[slot]),
            MoeExpertSelection::Shared => None,
        };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let tensor = artifact.tensor(matrix.role).map_err(|_| E::Geometry)?;
        let checked = descriptor(
            tensor.kind(),
            tensor.dimensions(),
            tensor.byte_length(),
            expert.is_some(),
            role == MoeMatrixRole::Down,
        )?;
        if tensor.shard() != 0
            || tensor.kind() != matrix.raw_kind
            || checked != (matrix.kind, matrix.row_bytes)
        {
            return Err(E::Geometry);
        }
        artifact
            .validate_tensor_source(matrix.role)
            .map_err(|_| E::Read)?;
        Ok(MoeWeightDescriptor {
            layer: weights.layer,
            expert,
            role: index(role) as u8,
            raw_kind: matrix.raw_kind,
            columns: matrix.columns,
            rows: matrix.rows,
            bytes: matrix
                .rows
                .checked_mul(matrix.row_bytes)
                .ok_or(E::Geometry)?,
        })
    }
    pub(crate) fn moe_shared_scalar_descriptor(
        &self,
        weights: &MoeExpertWeights,
    ) -> InputResult<MoeWeightDescriptor> {
        if !weights.matches(&self.identity(), weights.layer) {
            return Err(E::Metadata);
        }
        let role = TensorRole::Layer {
            layer: u8::try_from(weights.layer).map_err(|_| E::Range)?,
            role: LayerRole::FfnGateInpShared,
        };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
        if tensor.shard() != 0
            || tensor.kind() != 30
            || tensor.dimensions() != [N as u64]
            || tensor.byte_length() != (N * 2) as u64
        {
            return Err(E::Geometry);
        }
        artifact.validate_tensor_source(role).map_err(|_| E::Read)?;
        Ok(MoeWeightDescriptor {
            layer: weights.layer,
            expert: None,
            role: 3,
            raw_kind: 30,
            columns: N,
            rows: 1,
            bytes: N * 2,
        })
    }
    pub(crate) fn moe_shared_scalar(&self, weights: &MoeExpertWeights) -> InputResult<Box<[u8]>> {
        self.moe_shared_scalar_descriptor(weights)?;
        let role = TensorRole::Layer {
            layer: u8::try_from(weights.layer).map_err(|_| E::Range)?,
            role: LayerRole::FfnGateInpShared,
        };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        // The rank-one row-zero provider retains the original indexed owner.
        let mut scalar = Vec::new();
        scalar.try_reserve_exact(N * 2).map_err(|_| E::Allocation)?;
        artifact
            .stream_row(role, 0, |chunk| {
                if scalar
                    .len()
                    .checked_add(chunk.len())
                    .is_none_or(|v| v > N * 2)
                {
                    return Err(std::io::ErrorKind::InvalidData.into());
                }
                scalar.extend_from_slice(chunk);
                Ok(())
            })
            .map_err(|_| E::Read)?;
        if scalar.len() != N * 2 {
            return Err(E::Read);
        }
        if scalar
            .as_chunks::<2>()
            .0
            .iter()
            .any(|word| u16::from_le_bytes(*word) & 0x7f80 == 0x7f80)
        {
            return Err(E::NonFinite);
        }
        Ok(scalar.into_boxed_slice())
    }
    pub(crate) fn moe_expert_block(
        &self,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
        first: usize,
        count: usize,
    ) -> InputResult<MoeExpertBlock> {
        if !weights.matches(&self.identity(), weights.layer) {
            return Err(E::Metadata);
        }
        let matrix = weights.matrix(selection, role)?;
        validate_range(first, count, matrix.rows)?;
        let expert = match selection {
            MoeExpertSelection::Routed { slot } => Some(weights.selected[slot]),
            MoeExpertSelection::Shared => None,
        };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let tensor = artifact.tensor(matrix.role).map_err(|_| E::Geometry)?;
        let checked = descriptor(
            tensor.kind(),
            tensor.dimensions(),
            tensor.byte_length(),
            expert.is_some(),
            role == MoeMatrixRole::Down,
        )?;
        if tensor.shard() != 0
            || tensor.kind() != matrix.raw_kind
            || checked != (matrix.kind, matrix.row_bytes)
        {
            return Err(E::Geometry);
        }
        let limit = count.checked_mul(matrix.row_bytes).ok_or(E::Geometry)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
        // The retained owner streams one bounded tile or complete matrix. Chunks may
        // cross row boundaries; decoder admission still checks each exact row.
        let consume = |chunk: &[u8]| {
            if bytes
                .len()
                .checked_add(chunk.len())
                .is_none_or(|v| v > limit)
            {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            bytes.extend_from_slice(chunk);
            Ok(())
        };
        match expert {
            Some(id) => artifact.stream_expert_rows(
                matrix.role,
                u64::from(id),
                first as u64,
                count as u64,
                consume,
            ),
            None => artifact.stream_rows(matrix.role, first as u64, count as u64, consume),
        }
        .map_err(|_| E::Read)?;
        if bytes.len() != limit {
            return Err(E::Read);
        }
        for row in bytes.chunks_exact(matrix.row_bytes) {
            // Existing checked decoder admission rejects malformed nonfinite
            // scales. This is weight validation, never a host projection.
            let _finite = super::decode::row(matrix.raw_kind, row, matrix.columns)?;
        }
        Ok(MoeExpertBlock {
            kind: matrix.kind,
            columns: matrix.columns,
            rows: count,
            bytes: bytes.into_boxed_slice(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_ids_and_last_row_ranges_are_bounded() {
        let mut ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 511];
        assert_eq!(validate_selected(&ids), Ok(()));
        ids[9] = 8;
        assert_eq!(validate_selected(&ids), Err(E::Range));
        ids[9] = 512;
        assert_eq!(validate_selected(&ids), Err(E::Range));
        assert_eq!(validate_range(576, 64, FF), Ok(()));
        assert_eq!(validate_range(2496, 64, N), Ok(()));
        for (first, count) in [(640, 1), (0, 0), (0, 65), (usize::MAX, 1)] {
            assert_eq!(validate_range(first, count, FF), Err(E::Range));
        }
    }
    #[test]
    fn expert_roles_cannot_reinterpret_rank_format_or_packed_extent() {
        assert_eq!(
            descriptor(21, &[2560, 640, 512], 360448000, true, false),
            Ok((MoeMatrixKind::Iq3S, 1100))
        );
        assert_eq!(
            descriptor(20, &[640, 2560, 512], 471859200, true, true),
            Ok((MoeMatrixKind::RoutedIq4Nl, 360))
        );
        assert_eq!(
            descriptor(42, &[640, 2560, 512], 235929600, true, true),
            Ok((MoeMatrixKind::Q2_0, 180))
        );
        assert_eq!(
            descriptor(13, &[2560, 640], 1126400, false, false),
            Ok((MoeMatrixKind::Q5K, 1760))
        );
        assert_eq!(
            descriptor(8, &[640, 2560], 1740800, false, true),
            Ok((MoeMatrixKind::Q8_0, 680))
        );
        for (raw, dims, bytes) in [
            (21, &[640, 2560, 512][..], 360448000),
            (21, &[2560, 640][..], 360448000),
            (21, &[2560, 640, 512][..], 360447999),
        ] {
            assert_eq!(descriptor(raw, dims, bytes, true, false), Err(E::Geometry));
        }
        assert_eq!(matrix_kind(21, false, false), Err(E::UnsupportedKind));
        assert_eq!(matrix_kind(14, true, false), Err(E::UnsupportedKind));
        assert_eq!(matrix_kind(23, true, true), Err(E::UnsupportedKind));
    }
}
