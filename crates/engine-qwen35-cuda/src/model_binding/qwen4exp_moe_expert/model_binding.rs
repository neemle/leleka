//! Groups the submodules `model_binding_moe_descriptors`, `moe_expert_block_reads`.
//! Split out of `moe_expert` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "model_binding/model_binding_moe_descriptors.rs"]
mod model_binding_moe_descriptors;
#[path = "model_binding/moe_expert_block_reads.rs"]
mod moe_expert_block_reads;
