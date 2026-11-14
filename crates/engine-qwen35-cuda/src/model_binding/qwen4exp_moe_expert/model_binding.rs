//! Groups the submodules `model_binding_moe_descriptors`, `moe_expert_block_reads`.
//! Split out of `moe_expert` to keep its files under the line limit.

use super::{
    E, EXPERTS, FF, InputResult, LayerRole, Matrix, ModelBinding, MoeExpertBlock, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixRole, MoeRows, MoeWeightDescriptor, N, SELECTED, TensorRole, descriptor, index, routed_source_role,
    validate_range, validate_selected,
};

#[path = "model_binding/model_binding_moe_descriptors.rs"]
mod model_binding_moe_descriptors;
#[path = "model_binding/moe_expert_block_reads.rs"]
mod moe_expert_block_reads;
