//! Reading the selected rows of one MoE expert matrix from the verified artifact: request checks, resident and
//! streamed block reads.

use super::super::routed_source_descriptor::{check_matrix_tensor, selected_expert, validate_rows_finite};
use super::{
    E, InputResult, LayerRole, Matrix, ModelBinding, MoeExpertBlock, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixRole, MoeRows, MoeWeightDescriptor, TensorRole, validate_range,
};
use leleka_model_format::qwen4exp::{Qwen4ExpArtifact, RowRange};

/// A selected expert's rows from the resident bank, finite-checked by the proven encoded validators.
fn read_resident_block(
    artifact: &mut Qwen4ExpArtifact,
    matrix: &Matrix,
    (id, first, count): (u32, usize, usize),
    (mut bytes, limit): (Vec<u8>, usize),
) -> InputResult<Box<[u8]>> {
    // Immutable bank bytes supply the genuine selected source span.
    // The same final owner, full finite loop and later H2D still apply.
    bytes.resize(limit, 0);
    let bytes = artifact
        .read_expert_rows_owned(
            matrix.role,
            u64::from(id),
            RowRange { first: first as u64, count: count as u64 },
            bytes.into_boxed_slice(),
        )
        .map_err(|_| E::Read)?;
    if bytes.len() != limit {
        return Err(E::Read);
    }
    validate_rows_finite(&bytes, (matrix.row_bytes, matrix.raw_kind, matrix.columns), true)?;
    Ok(bytes)
}
/// The retained owner streams one bounded tile or complete matrix into `bytes`, which must end up `limit` long.
/// Chunks may cross row boundaries; decoder admission still checks each exact row.
fn stream_block(
    artifact: &mut Qwen4ExpArtifact,
    matrix: &Matrix,
    expert: Option<u32>,
    (first, count): (usize, usize),
    (bytes, limit): (&mut Vec<u8>, usize),
) -> InputResult<()> {
    let consume = |chunk: &[u8]| {
        if bytes.len().checked_add(chunk.len()).is_none_or(|v| v > limit) {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        bytes.extend_from_slice(chunk);
        Ok(())
    };
    match expert {
        Some(id) => artifact.stream_expert_rows(
            matrix.role,
            u64::from(id),
            RowRange { first: first as u64, count: count as u64 },
            consume,
        ),
        None => artifact.stream_rows(matrix.role, first as u64, count as u64, consume),
    }
    .map_err(|_| E::Read)?;
    if bytes.len() != limit {
        return Err(E::Read);
    }
    Ok(())
}

/// The shared gate scalar row of `n` values as BF16 words: streamed from the rank-one row-zero provider, which
/// retains the original indexed owner, and narrowed exactly when the file holds F32.
fn stream_gate_scalar(artifact: &mut Qwen4ExpArtifact, role: TensorRole, n: usize) -> InputResult<Vec<u8>> {
    let f32_file = artifact.tensor(role).map_err(|_| E::Geometry)?.kind() == 0;
    let file_bytes = if f32_file { n * 4 } else { n * 2 };
    let mut scalar = Vec::new();
    scalar.try_reserve_exact(file_bytes).map_err(|_| E::Allocation)?;
    artifact
        .stream_row(role, 0, |chunk| {
            if scalar.len().checked_add(chunk.len()).is_none_or(|v| v > file_bytes) {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            scalar.extend_from_slice(chunk);
            Ok(())
        })
        .map_err(|_| E::Read)?;
    if scalar.len() != file_bytes {
        return Err(E::Read);
    }
    if f32_file { super::super::super::moe_route::narrow_exactly(&scalar) } else { Ok(scalar) }
}

impl ModelBinding {
    pub(crate) fn moe_shared_scalar_descriptor(&self, weights: &MoeExpertWeights) -> InputResult<MoeWeightDescriptor> {
        if !weights.matches(&self.identity(), weights.layer) {
            return Err(E::Metadata);
        }
        let role = TensorRole::Layer {
            layer: u8::try_from(weights.layer).map_err(|_| E::Range)?,
            role: LayerRole::FfnGateInpShared,
        };
        let shape = self.routed_shape();
        let n = shape.n;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
        shape.gate_scalar_file_bytes(tensor.kind(), tensor.dimensions(), tensor.byte_length()).ok_or(E::Geometry)?;
        if tensor.shard() != 0 {
            return Err(E::Geometry);
        }
        artifact.validate_tensor_source(role).map_err(|_| E::Read)?;
        // An F32 scalar is delivered as the BF16 it equals, so the descriptor always names the BF16 form.
        Ok(MoeWeightDescriptor {
            layer: weights.layer,
            expert: None,
            role: 3,
            raw_kind: 30,
            columns: n,
            rows: 1,
            bytes: n * 2,
        })
    }
    pub(crate) fn moe_shared_scalar(&self, weights: &MoeExpertWeights) -> InputResult<Box<[u8]>> {
        let n = self.moe_shared_scalar_descriptor(weights)?.columns;
        let role = TensorRole::Layer {
            layer: u8::try_from(weights.layer).map_err(|_| E::Range)?,
            role: LayerRole::FfnGateInpShared,
        };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let scalar = stream_gate_scalar(&mut artifact, role, n)?;
        if scalar.as_chunks::<2>().0.iter().any(|word| u16::from_le_bytes(*word) & 0x7f80 == 0x7f80) {
            return Err(E::NonFinite);
        }
        Ok(scalar.into_boxed_slice())
    }
    /// The admitted matrix and selected expert of a block request, checked before the artifact is borrowed.
    fn block_request(
        &self,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
        (first, count): (usize, usize),
    ) -> InputResult<(Matrix, Option<u32>)> {
        if !weights.matches(&self.identity(), weights.layer) {
            return Err(E::Metadata);
        }
        let matrix = weights.matrix(selection, role)?;
        validate_range(self.routed_shape(), first, count, matrix.rows)?;
        Ok((matrix, selected_expert(weights, selection)))
    }
    pub(crate) fn moe_expert_block(
        &self,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
        rows: MoeRows,
    ) -> InputResult<MoeExpertBlock> {
        let MoeRows { first, count } = rows;
        let (matrix, expert) = self.block_request(weights, selection, role, (first, count))?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        check_matrix_tensor(
            self.routed_shape(),
            &artifact,
            (&matrix, (expert.is_some(), role == MoeMatrixRole::Down)),
        )?;
        let limit = count.checked_mul(matrix.row_bytes).ok_or(E::Geometry)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(limit).map_err(|_| E::Allocation)?;
        if let Some(id) = expert.filter(|_| artifact.resident_expert_source_report().is_some()) {
            let bytes = read_resident_block(&mut artifact, &matrix, (id, first, count), (bytes, limit))?;
            return Ok(MoeExpertBlock { kind: matrix.kind, columns: matrix.columns, rows: count, bytes });
        }
        stream_block(&mut artifact, &matrix, expert, (first, count), (&mut bytes, limit))?;
        let shape = (matrix.row_bytes, matrix.raw_kind, matrix.columns);
        // Unproven formats and shared matrices retain decoder admission.
        validate_rows_finite(&bytes, shape, expert.is_some())?;
        Ok(MoeExpertBlock { kind: matrix.kind, columns: matrix.columns, rows: count, bytes: bytes.into_boxed_slice() })
    }
}
