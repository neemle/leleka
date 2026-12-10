//! The four shared-expert descriptors of a layer, their fill and their raw buffers: common to the native
//! shared-weights loan and the target shared tail.

use super::{
    DeviceBuffer, EncodedWeight, Entry, Error, HashMap, ModelBinding, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, Result, binding_error,
};

const SHARED_ROLES: [MoeMatrixRole; 3] = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];

/// Gate, Up, Down and scalar descriptors of the shared expert, validated as one workspace set.
pub(in super::super) fn shared_descriptors(
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
) -> Result<[MoeWeightDescriptor; 4]> {
    let shared = MoeExpertSelection::Shared;
    let keys = [
        binding.moe_weight_descriptor(weights, shared, SHARED_ROLES[0]).map_err(binding_error)?,
        binding.moe_weight_descriptor(weights, shared, SHARED_ROLES[1]).map_err(binding_error)?,
        binding.moe_weight_descriptor(weights, shared, SHARED_ROLES[2]).map_err(binding_error)?,
        binding.moe_shared_scalar_descriptor(weights).map_err(binding_error)?,
    ];
    crate::qwen_forward::shared_expert_workspace::validate_descriptors(&keys, binding.dims())?;
    Ok(keys)
}

fn shared_bytes(
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    index: usize,
    key: &MoeWeightDescriptor,
) -> Result<Box<[u8]>> {
    if index == 3 {
        binding.moe_shared_scalar(weights).map_err(binding_error)
    } else {
        Ok(binding
            .moe_expert_block(
                weights,
                MoeExpertSelection::Shared,
                SHARED_ROLES[index],
                crate::model_binding::weight_binding::MoeRows { first: 0, count: key.rows },
            )
            .map_err(binding_error)?
            .into_bytes())
    }
}

/// The four resident raw buffers, each exactly its descriptor's charge; dual storage is refused.
pub(in super::super) fn raw_shared_buffers<'a, 'ctx>(
    main: &'a HashMap<MoeWeightDescriptor, Entry<'ctx>>,
    keys: &[MoeWeightDescriptor; 4],
) -> Result<[&'a DeviceBuffer<'ctx>; 4]> {
    let raw = |index: usize| -> Result<&'a DeviceBuffer<'ctx>> {
        let entry = main.get(&keys[index]).ok_or(Error::IdentityMismatch)?;
        if entry.charged_bytes != keys[index].bytes {
            return Err(Error::IdentityMismatch);
        }
        match &entry.weight {
            EncodedWeight::Raw(buffer) => Ok(buffer),
            EncodedWeight::Dual(_, _) => Err(Error::IdentityMismatch),
        }
    };
    Ok([raw(0)?, raw(1)?, raw(2)?, raw(3)?])
}

impl<'ctx> MoeWeightCache<'ctx> {
    /// Fills the four shared weights, none of which may evict another.
    pub(in super::super) fn fill_shared_weights(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        keys: &[MoeWeightDescriptor; 4],
    ) -> Result<()> {
        for (index, key) in keys.iter().enumerate() {
            let _ = self.main_entry_protected(*key, keys, || shared_bytes(binding, weights, index, key))?;
        }
        Ok(())
    }
}
