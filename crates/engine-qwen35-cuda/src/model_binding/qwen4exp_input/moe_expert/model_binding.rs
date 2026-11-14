//! Hub of the `ModelBinding` MoE accessors: expert matrix admission and preload descriptors (one child) and the
//! block reads of selected expert rows from the artifact (the other).

use super::{
    E, EXPERTS, FF, InputResult, LayerRole, Matrix, ModelBinding, MoeExpertBlock, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixRole, MoeRows, MoeWeightDescriptor, N, SELECTED, TensorRole, descriptor, index, routed_source_role,
    validate_range, validate_selected,
};

mod model_binding_moe_descriptors;
mod moe_expert_block_reads;
