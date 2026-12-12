//! Admission of one layer's routed and shared MoE matrices against the expected kind, shape and extent, and the
//! preload descriptors and blocks of routed experts that the MoE weight cache reads to preload pinned experts.

use super::super::routed_source_descriptor::validate_rows_finite;
use super::super::routed_source_descriptor::{check_matrix_tensor, check_moe_metadata, selected_expert};
use super::{
    E, InputResult, LayerRole, Matrix, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole,
    MoeWeightDescriptor, RoutedShape, TensorRole, descriptor, index, routed_source_role, validate_selected,
};
use leleka_model_format::qwen4exp::{Qwen4ExpArtifact, RowRange};

/// One expert matrix of a layer, admitted against its expected kind, shape and extent.
fn moe_matrix(
    shape: RoutedShape,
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
    let (kind, row_bytes) =
        descriptor(shape, (tensor.kind(), tensor.dimensions(), tensor.byte_length()), (routed, down))?;
    let (columns, rows) = shape.matrix(down);
    Ok(Matrix { role, kind, raw_kind: tensor.kind(), columns, rows, row_bytes })
}
/// The shared gate scalar of a layer: one row of the model width, BF16 or F32 that narrows to BF16 exactly.
fn check_gate_scalar(shape: RoutedShape, artifact: &Qwen4ExpArtifact, layer: u8) -> InputResult<()> {
    let role = TensorRole::Layer { layer, role: LayerRole::FfnGateInpShared };
    let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
    shape.gate_scalar_file_bytes(tensor.kind(), tensor.dimensions(), tensor.byte_length()).ok_or(E::Geometry)?;
    if tensor.shard() != 0 {
        return Err(E::Geometry);
    }
    Ok(())
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
/// The descriptor of one routed expert matrix, from its bound tensor.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn preload_key(
    shape: RoutedShape,
    artifact: &Qwen4ExpArtifact,
    tensor_role: TensorRole,
    (layer, expert, role): (u32, u32, MoeMatrixRole),
) -> InputResult<MoeWeightDescriptor> {
    let tensor = artifact.tensor(tensor_role).map_err(|_| E::Geometry)?;
    if tensor.shard() != 0 {
        return Err(E::Geometry);
    }
    let flags = (true, role == MoeMatrixRole::Down);
    let (_, row_bytes) = descriptor(shape, (tensor.kind(), tensor.dimensions(), tensor.byte_length()), flags)?;
    let (columns, rows) = shape.matrix(role == MoeMatrixRole::Down);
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
fn layer_matrices(
    shape: RoutedShape,
    artifact: &Qwen4ExpArtifact,
    layer: u8,
) -> InputResult<([Matrix; 3], [Matrix; 3])> {
    let make = |role: LayerRole, routed: bool, down: bool| moe_matrix(shape, artifact, layer, role, (routed, down));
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
    check_gate_scalar(shape, artifact, layer)?;
    Ok((routed, shared))
}

impl ModelBinding {
    /// The widths and counts of the routed layers of this model.
    pub(crate) fn routed_shape(&self) -> RoutedShape {
        RoutedShape::of(self.dims())
    }
    pub(crate) fn moe_expert_weights(&self, layer: u32, selected: &[u32]) -> InputResult<MoeExpertWeights> {
        let shape = self.routed_shape();
        validate_selected(shape, selected)?;
        if layer >= self.layer_count() {
            return Err(E::Range);
        }
        let layer_index = u8::try_from(layer).map_err(|_| E::Range)?;
        let artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        check_moe_metadata(shape, &artifact)?;
        let (routed, shared) = layer_matrices(shape, &artifact, layer_index)?;
        Ok(MoeExpertWeights { binding: self.identity(), layer, selected: selected.into(), routed, shared })
    }
    /// The weights of a route that selects `expert` in slot 0 and the next experts (wrapping) in the other slots: the
    /// way one expert is addressed by itself.
    pub(crate) fn moe_expert_weights_leading(&self, layer: u32, expert: u32) -> InputResult<MoeExpertWeights> {
        let shape = self.routed_shape();
        let ids: Vec<u32> = (0..shape.selected as u32).map(|i| (expert + i) % shape.experts as u32).collect();
        self.moe_expert_weights(layer, &ids)
    }
    /// The weights of a route over experts `0..selected`: the way a layer's shared tensors are addressed.
    pub(crate) fn moe_expert_weights_first(&self, layer: u32) -> InputResult<MoeExpertWeights> {
        let ids: Vec<u32> = (0..self.routed_shape().selected as u32).collect();
        self.moe_expert_weights(layer, &ids)
    }
    /// Actual bound tensor/expert address; no synthetic selected-route object.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn moe_preload_descriptor(
        &self,
        layer: u32,
        expert: u32,
        role: MoeMatrixRole,
    ) -> InputResult<MoeWeightDescriptor> {
        let shape = self.routed_shape();
        if layer >= self.layer_count() || expert >= shape.experts as u32 {
            return Err(E::Range);
        }
        let tensor_role =
            TensorRole::Layer { layer: u8::try_from(layer).map_err(|_| E::Range)?, role: routed_source_role(role) };
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        if self.layer_count() as usize != shape.layers {
            return Err(E::Metadata);
        }
        check_moe_metadata(shape, &artifact)?;
        let key = preload_key(shape, &artifact, tensor_role, (layer, expert, role))?;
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
        check_matrix_tensor(
            self.routed_shape(),
            &artifact,
            (&matrix, (expert.is_some(), role == MoeMatrixRole::Down)),
        )?;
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
