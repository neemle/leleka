//! Selected packed MoE rows from the original verified artifact owners.
use super::{
    BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, TensorRole,
};

#[path = "qwen4exp_moe_encoded_finite.rs"]
mod encoded_finite;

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
    // Consume the already admitted encoded owner; no recopy or new admission.
    pub(crate) fn into_bytes(self) -> Box<[u8]> {
        self.bytes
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
    /// Actual bound tensor/expert address; no synthetic selected-route object.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn moe_preload_descriptor(
        &self,
        layer: u32,
        expert: u32,
        role: MoeMatrixRole,
    ) -> InputResult<MoeWeightDescriptor> {
        if layer >= self.layer_count() || expert >= EXPERTS as u32 {
            return Err(E::Range);
        }
        let tensor_role = TensorRole::Layer {
            layer: u8::try_from(layer).map_err(|_| E::Range)?,
            role: match role {
                MoeMatrixRole::Gate => LayerRole::FfnGateExperts,
                MoeMatrixRole::Up => LayerRole::FfnUpExperts,
                MoeMatrixRole::Down => LayerRole::FfnDownExperts,
            },
        };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let t = artifact.topology();
        if self.layer_count() != 48
            || t.embedding_length() != N as u32
            || t.expert_count() != EXPERTS as u32
            || t.expert_used_count() != SELECTED as u32
            || t.expert_feed_forward_length() != FF as u32
            || t.expert_shared_feed_forward_length() != FF as u32
        {
            return Err(E::Metadata);
        }
        let tensor = artifact.tensor(tensor_role).map_err(|_| E::Geometry)?;
        if tensor.shard() != 0 {
            return Err(E::Geometry);
        }
        let (_, row_bytes) = descriptor(
            tensor.kind(),
            tensor.dimensions(),
            tensor.byte_length(),
            true,
            role == MoeMatrixRole::Down,
        )?;
        let (columns, rows) = if role == MoeMatrixRole::Down {
            (FF, N)
        } else {
            (N, FF)
        };
        let key = MoeWeightDescriptor {
            layer,
            expert: Some(expert),
            role: index(role) as u8,
            raw_kind: tensor.kind(),
            columns,
            rows,
            bytes: rows.checked_mul(row_bytes).ok_or(E::Geometry)?,
        };
        artifact
            .validate_tensor_source(tensor_role)
            .map_err(|_| E::Read)?;
        Ok(key)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn moe_preload_block(&self, key: MoeWeightDescriptor) -> InputResult<Box<[u8]>> {
        let role = match key.role {
            0 => MoeMatrixRole::Gate,
            1 => MoeMatrixRole::Up,
            2 => MoeMatrixRole::Down,
            _ => return Err(E::Range),
        };
        let expert = key.expert.ok_or(E::Range)?;
        if self.moe_preload_descriptor(key.layer, expert, role)? != key {
            return Err(E::Geometry);
        }
        let tensor_role = TensorRole::Layer {
            layer: u8::try_from(key.layer).map_err(|_| E::Range)?,
            role: match role {
                MoeMatrixRole::Gate => LayerRole::FfnGateExperts,
                MoeMatrixRole::Up => LayerRole::FfnUpExperts,
                MoeMatrixRole::Down => LayerRole::FfnDownExperts,
            },
        };
        let row_bytes = key.bytes.checked_div(key.rows).ok_or(E::Geometry)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(key.bytes)
            .map_err(|_| E::Allocation)?;
        bytes.resize(key.bytes, 0);
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let bytes = artifact
            .read_expert_rows_owned(tensor_role, u64::from(expert), 0, key.rows as u64,
                bytes.into_boxed_slice())
            .map_err(|_| E::Read)?;
        if bytes.len() != key.bytes {
            return Err(E::Read);
        }
        for row in bytes.chunks_exact(row_bytes) {
            if matches!(key.raw_kind, 18 | 21 | 22 | 23 | 20 | 42) {
                encoded_finite::validate_row(key.raw_kind, row, key.columns)?;
            } else {
                let _finite = super::decode::row(key.raw_kind, row, key.columns)?;
            }
        }
        Ok(bytes)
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
        if let Some(id) = expert.filter(|_| artifact.resident_expert_source_report().is_some()) {
            // Immutable bank bytes supply the genuine selected source span.
            // The same final owner, full finite loop and later H2D still apply.
            bytes.resize(limit, 0);
            let bytes = artifact
                .read_expert_rows_owned(
                    matrix.role,
                    u64::from(id),
                    first as u64,
                    count as u64,
                    bytes.into_boxed_slice(),
                )
                .map_err(|_| E::Read)?;
            if bytes.len() != limit {
                return Err(E::Read);
            }
            for row in bytes.chunks_exact(matrix.row_bytes) {
                if matches!(matrix.raw_kind, 18 | 21 | 22 | 23 | 20 | 42) {
                    encoded_finite::validate_row(matrix.raw_kind, row, matrix.columns)?;
                } else {
                    let _finite = super::decode::row(matrix.raw_kind, row, matrix.columns)?;
                }
            }
            return Ok(MoeExpertBlock {
                kind: matrix.kind,
                columns: matrix.columns,
                rows: count,
                bytes,
            });
        }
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
            if expert.is_some() && matches!(matrix.raw_kind, 18 | 21 | 22 | 23 | 20 | 42) {
                encoded_finite::validate_row(matrix.raw_kind, row, matrix.columns)?;
            } else {
                // Unproven formats and shared matrices retain decoder admission.
                let _finite = super::decode::row(matrix.raw_kind, row, matrix.columns)?;
            }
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

#[cfg(test)]
mod owned_payload_handoff {
    use super::{MoeExpertBlock, MoeMatrixKind};

    #[test]
    fn consumed_encoded_block_retains_allocation_and_whole_payload() {
        // Ownership-only synthetic bytes; not a model/finite/descriptor proof.
        // Multiple rows and every byte value exercise the entire moved span.
        let expected: Vec<u8> = (0..62_720)
            .map(|index| ((index * 37 + index / 256) % 256) as u8)
            .collect();
        let source = expected.clone().into_boxed_slice();
        let pointer = source.as_ptr();
        let block = MoeExpertBlock {
            kind: MoeMatrixKind::Iq3Xxs,
            columns: 2560,
            rows: 64,
            bytes: source,
        };
        assert_eq!(block.kind(), MoeMatrixKind::Iq3Xxs);
        assert_eq!(block.columns(), 2560);
        assert_eq!(block.rows(), 64);
        assert_eq!(block.bytes(), expected.as_slice());
        let payload = block.into_bytes();
        assert_eq!(payload.as_ptr(), pointer);
        assert_eq!(payload.len(), expected.len());
        assert_eq!(&*payload, expected.as_slice());
        // Only the moved owner remains; ordinary Drop releases it once.
        drop(payload);
    }
}

/// Stage1 source/binding-only group loan. Runtime current-row/Context/epoch
/// authority remains in the real qwen_forward caller; this is never its witness.
/// The actual artifact RefMut remains borrowed by the outer callback throughout.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) struct MoeRoutedSourceScope<'source, 'group> {
    binding: &'group ModelBinding,
    members: &'group [(&'group MoeExpertWeights, usize)],
    expert: u32,
    layer: u32,
    source: Option<leleka_model_format::qwen4exp::RoutedMoeSourceScope<'source>>,
    finished: bool,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn routed_source_descriptor(
    binding: &BindingIdentity,
    weights: &MoeExpertWeights,
    slot: usize,
    role: MoeMatrixRole,
    tensor: &leleka_model_format::qwen4exp::ResolvedTensor,
) -> InputResult<MoeWeightDescriptor> {
    if !weights.matches(binding, weights.layer) {
        return Err(E::Metadata);
    }
    let matrix = weights.matrix(MoeExpertSelection::Routed { slot }, role)?;
    let expert = *weights.selected.get(slot).ok_or(E::Range)?;
    let checked = descriptor(
        tensor.kind(),
        tensor.dimensions(),
        tensor.byte_length(),
        true,
        role == MoeMatrixRole::Down,
    )?;
    if tensor.shard() != 0
        || tensor.kind() != matrix.raw_kind
        || checked != (matrix.kind, matrix.row_bytes)
    {
        return Err(E::Geometry);
    }
    Ok(MoeWeightDescriptor {
        layer: weights.layer,
        expert: Some(expert),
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
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn routed_source_role(role: MoeMatrixRole) -> LayerRole {
    match role {
        MoeMatrixRole::Gate => LayerRole::FfnGateExperts,
        MoeMatrixRole::Up => LayerRole::FfnUpExperts,
        MoeMatrixRole::Down => LayerRole::FfnDownExperts,
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MoeRoutedSourceScope<'_, '_> {
    pub(crate) fn validate_binding(&self, binding: &ModelBinding) -> InputResult<()> {
        if !self.binding.identity().matches(&binding.identity()) || self.source.is_none() {
            return Err(E::Metadata);
        }
        Ok(())
    }
    pub(crate) fn descriptor(
        &self,
        member: usize,
        role: MoeMatrixRole,
    ) -> InputResult<MoeWeightDescriptor> {
        let (weights, slot) = *self.members.get(member).ok_or(E::Range)?;
        if weights.layer != self.layer || weights.selected.get(slot) != Some(&self.expert) {
            return Err(E::Metadata);
        }
        let tensor = self
            .source
            .as_ref()
            .ok_or(E::Read)?
            .tensor(routed_source_role(role))
            .map_err(|_| E::Geometry)?;
        let key = routed_source_descriptor(&self.binding.identity(), weights, slot, role, tensor)?;
        self.source
            .as_ref()
            .ok_or(E::Read)?
            .validate_descriptor(routed_source_role(role))
            .map_err(|_| E::Read)?;
        Ok(key)
    }
    /// Actual fixed-expert full encoded matrix, including original finite
    /// admission. The cold reader never reenters ModelBinding's RefCell.
    pub(crate) fn block(
        &mut self,
        member: usize,
        role: MoeMatrixRole,
    ) -> InputResult<MoeExpertBlock> {
        let key = self.descriptor(member, role)?;
        let (weights, slot) = self.members[member];
        let matrix = weights.matrix(MoeExpertSelection::Routed { slot }, role)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(key.bytes)
            .map_err(|_| E::Allocation)?;
        bytes.resize(key.bytes, 0);
        let bytes = self.source
            .as_mut()
            .ok_or(E::Read)?
            .read_matrix_owned(routed_source_role(role), bytes.into_boxed_slice())
            .map_err(|_| E::Read)?;
        if bytes.len() != key.bytes {
            return Err(E::Read);
        }
        for row in bytes.chunks_exact(matrix.row_bytes) {
            if matches!(matrix.raw_kind, 18 | 21 | 22 | 23 | 20 | 42) {
                encoded_finite::validate_row(matrix.raw_kind, row, matrix.columns)?;
            } else {
                let _finite = super::decode::row(matrix.raw_kind, row, matrix.columns)?;
            }
        }
        Ok(MoeExpertBlock {
            kind: matrix.kind,
            columns: matrix.columns,
            rows: matrix.rows,
            bytes,
        })
    }
    pub(crate) fn bank_span(&self, member: usize, role: MoeMatrixRole)
        -> InputResult<leleka_model_format::qwen4exp::ResidentExpertBankSpan> {
        let key = self.descriptor(member, role)?;
        let span = self.source.as_ref().ok_or(E::Read)?
            .resident_matrix_span(routed_source_role(role)).map_err(|_| E::Read)?;
        if span.bytes().len()!=key.bytes || span.raw_kind()!=key.raw_kind
            || span.expert()!=key.expert.ok_or(E::Metadata)? {return Err(E::Geometry);}
        Ok(span)
    }
    /// Validate the whole actual encoded matrix in place. Addressability is
    /// never a finite certificate: every staged role retains original order.
    pub(crate) fn mapped_span(&self, member: usize, role: MoeMatrixRole)
        -> InputResult<leleka_model_format::qwen4exp::ResidentExpertBankSpan> {
        let key = self.descriptor(member, role)?;
        let (weights, slot) = self.members[member];
        let matrix = weights.matrix(MoeExpertSelection::Routed { slot }, role)?;
        let span = self.bank_span(member, role)?;
        if span.bytes().len() != key.bytes || span.raw_kind() != key.raw_kind
            || span.expert() != key.expert.ok_or(E::Metadata)? { return Err(E::Geometry); }
        for row in span.bytes().chunks_exact(matrix.row_bytes) {
            if matches!(matrix.raw_kind, 18 | 21 | 22 | 23 | 20 | 42) {
                encoded_finite::validate_row(matrix.raw_kind, row, matrix.columns)?;
            } else { let _finite = super::decode::row(matrix.raw_kind, row, matrix.columns)?; }
        }
        Ok(span)
    }
    /// Required explicitly after the last private consumer and before accepting
    /// group outputs. Success consumes the source loan; no subsequent use/reset.
    pub(crate) fn finish(&mut self) -> InputResult<()> {
        self.finished = false;
        let source = self.source.take().ok_or(E::Read)?;
        let result = source.finish().map_err(|_| E::Read);
        self.finished = result.is_ok();
        result
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    /// Only a source fence, not a Context/row/session certificate. The future
    /// caller MUST validate actual current group rows/epoch/Context before this
    /// callback and again before accepting its private result after finish.
    pub(crate) fn with_moe_routed_source<T, F>(
        &self,
        members: &[(&MoeExpertWeights, usize)],
        map_source_error: impl Fn(E) -> F,
        execute: impl FnOnce(&mut MoeRoutedSourceScope<'_, '_>) -> std::result::Result<T, F>,
    ) -> std::result::Result<T, F> {
        if !(1..=64).contains(&members.len()) {
            return Err(map_source_error(E::Range));
        }
        let (first, first_slot) = members[0];
        if !first.matches(&self.identity(), first.layer) {
            return Err(map_source_error(E::Metadata));
        }
        let expert = *first
            .selected
            .get(first_slot)
            .ok_or(E::Range)
            .map_err(&map_source_error)?;
        if expert >= EXPERTS as u32 {
            return Err(map_source_error(E::Range));
        }
        for (weights, slot) in members {
            if !weights.matches(&self.identity(), first.layer) {
                return Err(map_source_error(E::Metadata));
            }
            let selected = weights
                .selected
                .get(*slot)
                .ok_or(E::Range)
                .map_err(&map_source_error)?;
            if *selected != expert {
                return Err(map_source_error(E::Metadata));
            }
        }
        let mut artifact = self
            .artifact
            .try_borrow_mut()
            .map_err(|_| map_source_error(E::Busy))?;
        let first_role = first
            .matrix(
                MoeExpertSelection::Routed { slot: first_slot },
                MoeMatrixRole::Gate,
            )
            .map_err(&map_source_error)?
            .role;
        // Preserve first Gate geometry BEFORE the first same-FD observation.
        routed_source_descriptor(
            &self.identity(),
            first,
            first_slot,
            MoeMatrixRole::Gate,
            artifact
                .tensor(first_role)
                .map_err(|_| map_source_error(E::Geometry))?,
        )
        .map_err(&map_source_error)?;
        let source = artifact
            .begin_routed_moe_source(first.layer, expert)
            .map_err(|_| map_source_error(E::Read))?;
        let mut scope = MoeRoutedSourceScope {
            binding: self,
            members,
            expert,
            layer: first.layer,
            source: Some(source),
            finished: false,
        };
        let result = execute(&mut scope);
        let explicitly_finished = scope.finished;
        // Always attempt the final same-FD observation on callback errors and
        // on a missing explicit finish. Preserve an existing callback primary.
        let cleanup = if scope.source.is_some() {
            scope.finish()
        } else if scope.finished {
            Ok(())
        } else {
            Err(E::Read)
        };
        match result {
            Err(primary) => Err(primary),
            Ok(value) if explicitly_finished => cleanup.map(|()| value).map_err(&map_source_error),
            Ok(_) => {
                cleanup.map_err(&map_source_error)?;
                Err(map_source_error(E::Read))
            }
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'group> MoeRoutedSourceScope<'_, 'group> {
    /// Inside a group scope (`with_moe_routed_group_source`): make `members` (one job's route, all
    /// selecting one expert of this layer) the scope's members, with exactly the member checks a new
    /// `with_moe_routed_source` scope applies, without a new source observation. Every descriptor,
    /// span and admission request afterwards is validated as in a per-expert scope.
    pub(crate) fn retarget(&mut self, members: &'group [(&'group MoeExpertWeights, usize)]) -> InputResult<()> {
        let (first, first_slot) = *members.first().ok_or(E::Range)?;
        if members.len() > 64 || !first.matches(&self.binding.identity(), self.layer) {
            return Err(E::Metadata);
        }
        let expert = *first.selected.get(first_slot).ok_or(E::Range)?;
        if expert >= EXPERTS as u32 {
            return Err(E::Range);
        }
        for (weights, slot) in members {
            if !weights.matches(&self.binding.identity(), self.layer) {
                return Err(E::Metadata);
            }
            if weights.selected.get(*slot) != Some(&expert) {
                return Err(E::Metadata);
            }
        }
        let source = self.source.as_mut().ok_or(E::Read)?;
        // Preserve the first Gate geometry check of a fresh scope.
        let tensor = source.tensor(routed_source_role(MoeMatrixRole::Gate)).map_err(|_| E::Geometry)?;
        routed_source_descriptor(&self.binding.identity(), first, first_slot, MoeMatrixRole::Gate, tensor)?;
        source.retarget(expert).map_err(|_| E::Range)?;
        self.members = members;
        self.expert = expert;
        Ok(())
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    /// One source fence for a whole layer group (generate.cpp reads a group's experts under one
    /// source): `jobs` holds one route per job, all of one layer. The callback starts on `jobs[0]`
    /// and moves to every other job with `retarget`, which applies the same member checks; every
    /// descriptor/span request is validated per job exactly as in `with_moe_routed_source`. Same
    /// finish discipline: the callback must finish, and a callback error still observes the source.
    pub(crate) fn with_moe_routed_group_source<'g, T, F>(
        &'g self,
        jobs: &'g [[(&'g MoeExpertWeights, usize); 1]],
        map_source_error: impl Fn(E) -> F,
        execute: impl FnOnce(&mut MoeRoutedSourceScope<'_, 'g>) -> std::result::Result<T, F>,
    ) -> std::result::Result<T, F> {
        let members: &'g [(&'g MoeExpertWeights, usize)] = jobs.first().ok_or(E::Range).map_err(&map_source_error)?;
        let (first, first_slot) = members[0];
        if !first.matches(&self.identity(), first.layer) {
            return Err(map_source_error(E::Metadata));
        }
        if jobs.iter().any(|job| !job[0].0.matches(&self.identity(), first.layer)) {
            return Err(map_source_error(E::Metadata));
        }
        let expert = *first.selected.get(first_slot).ok_or(E::Range).map_err(&map_source_error)?;
        if expert >= EXPERTS as u32 {
            return Err(map_source_error(E::Range));
        }
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| map_source_error(E::Busy))?;
        let first_role = first
            .matrix(MoeExpertSelection::Routed { slot: first_slot }, MoeMatrixRole::Gate)
            .map_err(&map_source_error)?
            .role;
        routed_source_descriptor(
            &self.identity(),
            first,
            first_slot,
            MoeMatrixRole::Gate,
            artifact.tensor(first_role).map_err(|_| map_source_error(E::Geometry))?,
        )
        .map_err(&map_source_error)?;
        let source = artifact.begin_routed_moe_source(first.layer, expert).map_err(|_| map_source_error(E::Read))?;
        let mut scope = MoeRoutedSourceScope { binding: self, members, expert, layer: first.layer, source: Some(source), finished: false };
        let result = execute(&mut scope);
        let explicitly_finished = scope.finished;
        let cleanup = if scope.source.is_some() {
            scope.finish()
        } else if scope.finished {
            Ok(())
        } else {
            Err(E::Read)
        };
        match result {
            Err(primary) => Err(primary),
            Ok(value) if explicitly_finished => cleanup.map(|()| value).map_err(&map_source_error),
            Ok(_) => {
                cleanup.map_err(&map_source_error)?;
                Err(map_source_error(E::Read))
            }
        }
    }
}

// Direct bound shared descriptors. No selected route is created for preload.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    pub(crate) fn moe_shared_preload_descriptors(
        &self, layer: u32,
    ) -> InputResult<[MoeWeightDescriptor; 4]> {
        if layer >= self.layer_count() { return Err(E::Range); }
        let layer_index = u8::try_from(layer).map_err(|_| E::Range)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let t = artifact.topology();
        if self.layer_count() != 48 || t.embedding_length() != N as u32
            || t.expert_count() != EXPERTS as u32 || t.expert_used_count() != SELECTED as u32
            || t.expert_feed_forward_length() != FF as u32
            || t.expert_shared_feed_forward_length() != FF as u32
        { return Err(E::Metadata); }
        let roles = [LayerRole::FfnGateShared, LayerRole::FfnUpShared,
            LayerRole::FfnDownShared, LayerRole::FfnGateInpShared];
        let mut keys = [MoeWeightDescriptor { layer, expert: None, role: 0,
            raw_kind: 0, columns: 0, rows: 0, bytes: 0 }; 4];
        for (index, role) in roles.into_iter().enumerate() {
            let role = TensorRole::Layer { layer: layer_index, role };
            let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
            if tensor.shard() != 0 { return Err(E::Geometry); }
            let (columns, rows, bytes) = if index == 3 {
                if tensor.kind() != 30 || tensor.dimensions() != [N as u64]
                    || tensor.byte_length() != (N * 2) as u64
                { return Err(E::Geometry); }
                (N, 1, N * 2)
            } else {
                let (_, row_bytes) = descriptor(tensor.kind(), tensor.dimensions(),
                    tensor.byte_length(), false, index == 2)?;
                let (columns, rows) = if index == 2 { (FF, N) } else { (N, FF) };
                (columns, rows, rows.checked_mul(row_bytes).ok_or(E::Geometry)?)
            };
            keys[index] = MoeWeightDescriptor { layer, expert: None, role: index as u8,
                raw_kind: tensor.kind(), columns, rows, bytes };
            artifact.validate_tensor_source(role).map_err(|_| E::Read)?;
        }
        Ok(keys)
    }
    pub(crate) fn moe_shared_preload_block(
        &self, key: MoeWeightDescriptor,
    ) -> InputResult<Box<[u8]>> {
        if key.expert.is_some() || key.role >= 4 { return Err(E::Range); }
        if self.moe_shared_preload_descriptors(key.layer)?[usize::from(key.role)] != key {
            return Err(E::Geometry);
        }
        let role = TensorRole::Layer { layer: u8::try_from(key.layer).map_err(|_| E::Range)?,
            role: match key.role { 0 => LayerRole::FfnGateShared, 1 => LayerRole::FfnUpShared,
                2 => LayerRole::FfnDownShared, 3 => LayerRole::FfnGateInpShared,
                _ => return Err(E::Range) } };
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(key.bytes).map_err(|_| E::Allocation)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let consume = |chunk: &[u8]| {
            if bytes.len().checked_add(chunk.len()).is_none_or(|n| n > key.bytes) {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            bytes.extend_from_slice(chunk);
            Ok(())
        };
        if key.role == 3 { artifact.stream_row(role, 0, consume) }
        else { artifact.stream_rows(role, 0, key.rows as u64, consume) }
            .map_err(|_| E::Read)?;
        if bytes.len() != key.bytes { return Err(E::Read); }
        if key.role == 3 {
            if bytes.as_chunks::<2>().0.iter()
                .any(|word| u16::from_le_bytes(*word) & 0x7f80 == 0x7f80)
            { return Err(E::NonFinite); }
        } else {
            let row_bytes = key.bytes.checked_div(key.rows).ok_or(E::Geometry)?;
            // SAME original shared decoder admission, including every output.
            for row in bytes.chunks_exact(row_bytes) {
                let _finite = super::decode::row(key.raw_kind, row, key.columns)?;
            }
        }
        Ok(bytes.into_boxed_slice())
    }
}
