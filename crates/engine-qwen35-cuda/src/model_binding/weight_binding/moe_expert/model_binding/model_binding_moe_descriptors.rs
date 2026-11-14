//! Admission of one layer's routed and shared MoE matrices against the expected kind, shape and extent, and the
//! preload descriptors and blocks of routed experts that the MoE weight cache reads to preload pinned experts.

use super::super::routed_source_descriptor::validate_rows_finite;
use super::super::routed_source_descriptor::{check_matrix_tensor, check_moe_metadata, selected_expert};
use super::{
    E, EXPERTS, FF, InputResult, LayerRole, Matrix, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole,
    MoeWeightDescriptor, N, SELECTED, TensorRole, descriptor, index, routed_source_role, validate_selected,
};
use leleka_model_format::qwen4exp::{Qwen4ExpArtifact, RowRange};

/// One expert matrix of a layer, admitted against its expected kind, shape and extent.
fn moe_matrix(
    artifact: &Qwen4ExpArtifact,
    layer: u8,
    role: LayerRole,
    (routed, down): (bool, bool),
) -> InputResult<Matrix> {
    let role = TensorRole::Layer { layer, role };
    let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
    if tensor.shard() != 0 {
        return Err(E::Geometry);
    }
    let (kind, row_bytes) = descriptor(tensor.kind(), tensor.dimensions(), tensor.byte_length(), routed, down)?;
    let (columns, rows) = if down { (FF, N) } else { (N, FF) };
    Ok(Matrix { role, kind, raw_kind: tensor.kind(), columns, rows, row_bytes })
}
/// The shared gate scalar of a layer: one BF16 row of the model width.
fn check_gate_scalar(artifact: &Qwen4ExpArtifact, layer: u8) -> InputResult<()> {
    let role = TensorRole::Layer { layer, role: LayerRole::FfnGateInpShared };
    let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
    if tensor.kind() != 30
        || tensor.shard() != 0
        || tensor.dimensions() != [N as u64]
        || tensor.byte_length() != (N * 2) as u64
    {
        return Err(E::Geometry);
    }
    Ok(())
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
/// The descriptor of one routed expert matrix, from its bound tensor.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn preload_key(
    artifact: &Qwen4ExpArtifact,
    tensor_role: TensorRole,
    (layer, expert, role): (u32, u32, MoeMatrixRole),
) -> InputResult<MoeWeightDescriptor> {
    let tensor = artifact.tensor(tensor_role).map_err(|_| E::Geometry)?;
    if tensor.shard() != 0 {
        return Err(E::Geometry);
    }
    let (_, row_bytes) =
        descriptor(tensor.kind(), tensor.dimensions(), tensor.byte_length(), true, role == MoeMatrixRole::Down)?;
    let (columns, rows) = if role == MoeMatrixRole::Down { (FF, N) } else { (N, FF) };
    Ok(MoeWeightDescriptor {
        layer,
        expert: Some(expert),
        role: index(role) as u8,
        raw_kind: tensor.kind(),
        columns,
        rows,
        bytes: rows.checked_mul(row_bytes).ok_or(E::Geometry)?,
    })
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
/// The matrix role a preload descriptor names.
fn preload_matrix_role(role: u8) -> InputResult<MoeMatrixRole> {
    match role {
        0 => Ok(MoeMatrixRole::Gate),
        1 => Ok(MoeMatrixRole::Up),
        2 => Ok(MoeMatrixRole::Down),
        _ => Err(E::Range),
    }
}

/// The routed and shared matrices of a layer (gate, up, down each), then its shared gate scalar.
fn layer_matrices(artifact: &Qwen4ExpArtifact, layer: u8) -> InputResult<([Matrix; 3], [Matrix; 3])> {
    let make = |role: LayerRole, routed: bool, down: bool| moe_matrix(artifact, layer, role, (routed, down));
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
    check_gate_scalar(artifact, layer)?;
    Ok((routed, shared))
}

impl ModelBinding {
    pub(crate) fn moe_expert_weights(&self, layer: u32, selected: [u32; SELECTED]) -> InputResult<MoeExpertWeights> {
        validate_selected(&selected)?;
        if layer >= self.layer_count() {
            return Err(E::Range);
        }
        let layer_index = u8::try_from(layer).map_err(|_| E::Range)?;
        let artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        check_moe_metadata(&artifact)?;
        let (routed, shared) = layer_matrices(&artifact, layer_index)?;
        Ok(MoeExpertWeights { binding: self.identity(), layer, selected, routed, shared })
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
        let tensor_role =
            TensorRole::Layer { layer: u8::try_from(layer).map_err(|_| E::Range)?, role: routed_source_role(role) };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        if self.layer_count() != 48 {
            return Err(E::Metadata);
        }
        check_moe_metadata(&artifact)?;
        let key = preload_key(&artifact, tensor_role, (layer, expert, role))?;
        artifact.validate_tensor_source(tensor_role).map_err(|_| E::Read)?;
        Ok(key)
    }
    /// The matrix role and expert of a preload descriptor that names the actual bound tensor.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_preload_key(&self, key: &MoeWeightDescriptor) -> InputResult<(MoeMatrixRole, u32)> {
        let role = preload_matrix_role(key.role)?;
        let expert = key.expert.ok_or(E::Range)?;
        if self.moe_preload_descriptor(key.layer, expert, role)? != *key {
            return Err(E::Geometry);
        }
        Ok((role, expert))
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn moe_preload_block(&self, key: MoeWeightDescriptor) -> InputResult<Box<[u8]>> {
        let (role, expert) = self.check_preload_key(&key)?;
        let tensor_role =
            TensorRole::Layer { layer: u8::try_from(key.layer).map_err(|_| E::Range)?, role: routed_source_role(role) };
        let row_bytes = key.bytes.checked_div(key.rows).ok_or(E::Geometry)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(key.bytes).map_err(|_| E::Allocation)?;
        bytes.resize(key.bytes, 0);
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let bytes = artifact
            .read_expert_rows_owned(
                tensor_role,
                u64::from(expert),
                RowRange { first: 0, count: key.rows as u64 },
                bytes.into_boxed_slice(),
            )
            .map_err(|_| E::Read)?;
        if bytes.len() != key.bytes {
            return Err(E::Read);
        }
        validate_rows_finite(&bytes, (row_bytes, key.raw_kind, key.columns), true)?;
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
        let expert = selected_expert(weights, selection);
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        check_matrix_tensor(&artifact, &matrix, (expert.is_some(), role == MoeMatrixRole::Down))?;
        artifact.validate_tensor_source(matrix.role).map_err(|_| E::Read)?;
        Ok(MoeWeightDescriptor {
            layer: weights.layer,
            expert,
            role: index(role) as u8,
            raw_kind: matrix.raw_kind,
            columns: matrix.columns,
            rows: matrix.rows,
            bytes: matrix.rows.checked_mul(matrix.row_bytes).ok_or(E::Geometry)?,
        })
    }
}
