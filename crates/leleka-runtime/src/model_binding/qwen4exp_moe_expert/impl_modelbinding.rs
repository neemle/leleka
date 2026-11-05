//! Moved out of the parent module by STRA-338: impl ModelBinding.

#[allow(unused_imports)]
use super::*;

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
                let _finite = super::super::decode::row(key.raw_kind, row, key.columns)?;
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
                    let _finite = super::super::decode::row(matrix.raw_kind, row, matrix.columns)?;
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
                let _finite = super::super::decode::row(matrix.raw_kind, row, matrix.columns)?;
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
