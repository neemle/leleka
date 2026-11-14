//! Admission and naming for provisional expert capture: the memory check against the source cap and headroom,
//! the GGUF name of a routed-expert tensor per role, and the checked bank descriptor built from the tensor index.

use super::{
    BankDescriptor, FUTURE_HEADROOM, LayerRole, ResidentExpertSourceError, ResolvedTensor, SOURCE_CAP, TensorIndex,
    TensorRole, checked_descriptor,
};

pub(super) fn capture_admit(capacity: usize, future: usize, available: usize) -> Result<(), ResidentExpertSourceError> {
    let headroom = usize::try_from(FUTURE_HEADROOM).map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
    if capacity as u64 > SOURCE_CAP
        || capacity.checked_add(future).and_then(|n| n.checked_add(headroom)).is_none_or(|n| n > available)
    {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    Ok(())
}

/// The GGUF name of the routed-expert tensor a role stands for.
fn expert_tensor_name(role: TensorRole) -> Result<String, ResidentExpertSourceError> {
    let TensorRole::Layer { layer, role: layer_role } = role else {
        return Err(ResidentExpertSourceError::Geometry);
    };
    let suffix = match layer_role {
        LayerRole::FfnGateExperts => "ffn_gate_exps.weight",
        LayerRole::FfnUpExperts => "ffn_up_exps.weight",
        LayerRole::FfnDownExperts => "ffn_down_exps.weight",
        _ => return Err(ResidentExpertSourceError::Geometry),
    };
    Ok(format!("blk.{layer}.{suffix}"))
}

pub(super) fn provisional_descriptor(
    index: &TensorIndex,
    role: TensorRole,
) -> Result<BankDescriptor, ResidentExpertSourceError> {
    let name = expert_tensor_name(role)?;
    let (tensor_number, tensor) = index
        .tensors
        .iter()
        .enumerate()
        .find(|(_, tensor)| tensor.name == name)
        .ok_or(ResidentExpertSourceError::Geometry)?;
    let absolute_start =
        index.summary.data_start.checked_add(tensor.offset).ok_or(ResidentExpertSourceError::Geometry)?;
    let resolved = ResolvedTensor {
        shard: 0,
        tensor_number,
        name,
        kind: tensor.kind,
        dimensions: tensor.dimensions.clone(),
        absolute_start,
        byte_length: tensor.bytes,
        file_size: index.summary.file_size,
    };
    let descriptor = checked_descriptor(role, &resolved)?;
    if absolute_start.checked_add(descriptor.bytes as u64).is_none_or(|n| n > descriptor.file_size) {
        return Err(ResidentExpertSourceError::Geometry);
    }
    Ok(descriptor)
}
