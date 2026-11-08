//! Moved out of the parent module by STRA-338: impl MoeBatchPrefix.

#[allow(unused_imports)]
use super::*;

#[path = "moe_batch_prefix/combine_stage.rs"]
mod combine_stage;
#[path = "moe_batch_prefix/moe_batch_prefix_router_pack.rs"]
mod moe_batch_prefix_router_pack;
#[path = "moe_batch_prefix/shared_expert_projections.rs"]
mod shared_expert_projections;
