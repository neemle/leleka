//! Moved out of the parent module by STRA-338: impl ModelBinding (2).

#[allow(unused_imports)]
use super::*;


impl ModelBinding {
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
                    let _finite = super::super::super::decode::row(matrix.raw_kind, row, matrix.columns)?;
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
                let _finite = super::super::super::decode::row(matrix.raw_kind, row, matrix.columns)?;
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
