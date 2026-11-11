//! Moved out of the parent module by STRA-338: impl OriginalMmqLayer.

#[allow(unused_imports)]
use super::*;

#[path = "original_mmq_layer/finite_and_quantize.rs"]
mod finite_and_quantize;
#[path = "original_mmq_layer/group_projection.rs"]
mod group_projection;
#[path = "original_mmq_layer/original_mmq_layer_stage_experts.rs"]
mod original_mmq_layer_stage_experts;
