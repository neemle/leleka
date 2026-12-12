//! The routed-source group scope (`MoeRoutedSourceScope`): retargeting it to a new set of experts with member checks,
//! and the shared-expert preload descriptors and blocks streamed from the artifact.

use super::routed_source_descriptor::check_moe_metadata;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::routed_source_descriptor::run_routed_scope;
use super::{
    E, InputResult, LayerRole, ModelBinding, MoeExpertWeights, MoeMatrixRole, MoeRoutedSourceScope, MoeWeightDescriptor,
    RoutedShape, TensorRole, descriptor, routed_source_descriptor, routed_source_role,
};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'group> MoeRoutedSourceScope<'_, 'group> {
    /// Inside a group scope (`with_moe_routed_group_source`): make `members` (one job's route, all
    /// selecting one expert of this layer) the scope's members, with exactly the member checks a new
    /// `with_moe_routed_source` scope applies, without a new source observation. Every descriptor,
    /// span and admission request afterwards is validated as in a per-expert scope.
    pub(crate) fn retarget(&mut self, members: &'group [(&'group MoeExpertWeights, usize)]) -> InputResult<()> {
        let (first, first_slot, expert) = self.check_first_member(members)?;
        self.check_members(members, expert)?;
        let source = self.source.as_mut().ok_or(E::Read)?;
        // Preserve the first Gate geometry check of a fresh scope.
        let tensor = source.tensor(routed_source_role(MoeMatrixRole::Gate)).map_err(|_| E::Geometry)?;
        let shape = self.binding.routed_shape();
        routed_source_descriptor((shape, &self.binding.identity()), first, first_slot, MoeMatrixRole::Gate, tensor)?;
        source.retarget(expert).map_err(|_| E::Range)?;
        self.members = members;
        self.expert = expert;
        Ok(())
    }

    /// The first member, its slot and the expert it selects; the count and layer limits of a scope apply.
    fn check_first_member(
        &self,
        members: &'group [(&'group MoeExpertWeights, usize)],
    ) -> InputResult<(&'group MoeExpertWeights, usize, u32)> {
        let (first, first_slot) = *members.first().ok_or(E::Range)?;
        if members.len() > 64 || !first.matches(&self.binding.identity(), self.layer) {
            return Err(E::Metadata);
        }
        let expert = *first.selected.get(first_slot).ok_or(E::Range)?;
        if expert >= self.binding.routed_shape().experts as u32 {
            return Err(E::Range);
        }
        Ok((first, first_slot, expert))
    }

    /// Every member belongs to this layer and selects `expert` in its slot.
    fn check_members(&self, members: &[(&MoeExpertWeights, usize)], expert: u32) -> InputResult<()> {
        for (weights, slot) in members {
            if !weights.matches(&self.binding.identity(), self.layer) {
                return Err(E::Metadata);
            }
            if weights.selected.get(*slot) != Some(&expert) {
                return Err(E::Metadata);
            }
        }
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
        if expert >= self.routed_shape().experts as u32 {
            return Err(map_source_error(E::Range));
        }
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| map_source_error(E::Busy))?;
        let source = self.open_routed_source(&mut artifact, (first, first_slot), expert, &map_source_error)?;
        run_routed_scope(self, members, (first.layer, expert, source), map_source_error, execute)
    }
}

// Direct bound shared descriptors. No selected route is created for preload.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    pub(crate) fn moe_shared_preload_descriptors(&self, layer: u32) -> InputResult<[MoeWeightDescriptor; 4]> {
        if layer >= self.layer_count() {
            return Err(E::Range);
        }
        let layer_index = u8::try_from(layer).map_err(|_| E::Range)?;
        let shape = self.routed_shape();
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        if self.layer_count() as usize != shape.layers {
            return Err(E::Metadata);
        }
        check_moe_metadata(shape, &artifact)?;
        let roles =
            [LayerRole::FfnGateShared, LayerRole::FfnUpShared, LayerRole::FfnDownShared, LayerRole::FfnGateInpShared];
        let mut keys =
            [MoeWeightDescriptor { layer, expert: None, role: 0, raw_kind: 0, columns: 0, rows: 0, bytes: 0 }; 4];
        for (index, role) in roles.into_iter().enumerate() {
            keys[index] = shared_preload_key(shape, &mut artifact, (layer, layer_index), (index, role))?;
        }
        Ok(keys)
    }
    pub(crate) fn moe_shared_preload_block(&self, key: MoeWeightDescriptor) -> InputResult<Box<[u8]>> {
        if key.expert.is_some() || key.role >= 4 {
            return Err(E::Range);
        }
        if self.moe_shared_preload_descriptors(key.layer)?[usize::from(key.role)] != key {
            return Err(E::Geometry);
        }
        let role = shared_tensor_role(&key)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(key.bytes).map_err(|_| E::Allocation)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        stream_shared_bytes(&mut artifact, role, &key, &mut bytes)?;
        validate_shared_bytes(&key, &bytes)?;
        Ok(bytes.into_boxed_slice())
    }
}

/// The bound tensor a shared preload descriptor names.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn shared_tensor_role(key: &MoeWeightDescriptor) -> InputResult<TensorRole> {
    Ok(TensorRole::Layer {
        layer: u8::try_from(key.layer).map_err(|_| E::Range)?,
        role: match key.role {
            0 => LayerRole::FfnGateShared,
            1 => LayerRole::FfnUpShared,
            2 => LayerRole::FfnDownShared,
            3 => LayerRole::FfnGateInpShared,
            _ => return Err(E::Range),
        },
    })
}

/// The extent of one shared preload tensor: (columns, rows, bytes). Index 3 is the gate scalar.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn shared_preload_extent(
    shape: RoutedShape,
    tensor: &leleka_model_format::qwen4exp::ResolvedTensor,
    index: usize,
) -> InputResult<(usize, usize, usize)> {
    if index == 3 {
        shape.gate_scalar_file_bytes(tensor.kind(), tensor.dimensions(), tensor.byte_length()).ok_or(E::Geometry)?;
        return Ok((shape.n, 1, shape.n * 2));
    }
    let flags = (false, index == 2);
    let (_, row_bytes) = descriptor(shape, (tensor.kind(), tensor.dimensions(), tensor.byte_length()), flags)?;
    let (columns, rows) = shape.matrix(index == 2);
    Ok((columns, rows, rows.checked_mul(row_bytes).ok_or(E::Geometry)?))
}
/// The descriptor of one shared preload tensor; validates its retained source.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn shared_preload_key(
    shape: RoutedShape,
    artifact: &mut leleka_model_format::qwen4exp::Qwen4ExpArtifact,
    (layer, layer_index): (u32, u8),
    (index, role): (usize, LayerRole),
) -> InputResult<MoeWeightDescriptor> {
    let role = TensorRole::Layer { layer: layer_index, role };
    let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
    if tensor.shard() != 0 {
        return Err(E::Geometry);
    }
    let (columns, rows, bytes) = shared_preload_extent(shape, tensor, index)?;
    // The gate scalar is always delivered in its BF16 form, whatever the file holds.
    let raw_kind = if index == 3 { 30 } else { tensor.kind() };
    let key = MoeWeightDescriptor { layer, expert: None, role: index as u8, raw_kind, columns, rows, bytes };
    artifact.validate_tensor_source(role).map_err(|_| E::Read)?;
    Ok(key)
}
/// Bytes the file holds for the tensor of `key`: twice the BF16 gate scalar when the file stores it as F32.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn shared_file_bytes(
    artifact: &leleka_model_format::qwen4exp::Qwen4ExpArtifact,
    role: TensorRole,
    key: &MoeWeightDescriptor,
) -> InputResult<usize> {
    let f32_scalar = key.role == 3 && artifact.tensor(role).map_err(|_| E::Geometry)?.kind() == 0;
    Ok(if f32_scalar { key.bytes * 2 } else { key.bytes })
}
/// Stream the shared tensor of `key` into `bytes`, which must end up exactly `key.bytes` long.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn stream_shared_bytes(
    artifact: &mut leleka_model_format::qwen4exp::Qwen4ExpArtifact,
    role: TensorRole,
    key: &MoeWeightDescriptor,
    bytes: &mut Vec<u8>,
) -> InputResult<()> {
    let file_bytes = shared_file_bytes(artifact, role, key)?;
    let consume = |chunk: &[u8]| {
        if bytes.len().checked_add(chunk.len()).is_none_or(|n| n > file_bytes) {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        bytes.extend_from_slice(chunk);
        Ok(())
    };
    if key.role == 3 {
        artifact.stream_row(role, 0, consume)
    } else {
        artifact.stream_rows(role, 0, key.rows as u64, consume)
    }
    .map_err(|_| E::Read)?;
    if bytes.len() != file_bytes {
        return Err(E::Read);
    }
    if file_bytes != key.bytes {
        *bytes = super::super::moe_route::narrow_exactly(bytes)?;
    }
    Ok(())
}
/// The finite admission of the streamed shared tensor: the gate scalar's words, or every row by the original decoder.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn validate_shared_bytes(key: &MoeWeightDescriptor, bytes: &[u8]) -> InputResult<()> {
    if key.role == 3 {
        if bytes.as_chunks::<2>().0.iter().any(|word| u16::from_le_bytes(*word) & 0x7f80 == 0x7f80) {
            return Err(E::NonFinite);
        }
    } else {
        let row_bytes = key.bytes.checked_div(key.rows).ok_or(E::Geometry)?;
        // SAME original shared decoder admission, including every output.
        for row in bytes.chunks_exact(row_bytes) {
            let _finite = super::super::decode::row(key.raw_kind, row, key.columns)?;
        }
    }
    Ok(())
}
