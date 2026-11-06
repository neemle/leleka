//! Selected adaptive resident queue / owned native CPU misses into real packets.
//! No coverage is published before completed transport and current-row checks.
use super::*;
use crate::qwen_forward::cpu_expert_miss::runtime_error;

#[path = "moe_group_adaptive_packets/project_adaptive_packets_fn.rs"]
mod project_adaptive_packets_fn;
#[allow(unused_imports)]
pub(super) use project_adaptive_packets_fn::project_adaptive_packets;
#[path = "moe_group_adaptive_packets/packet_plan_fn.rs"]
mod packet_plan_fn;
#[path = "moe_group_adaptive_packets/packet_wave_fn.rs"]
mod packet_wave_fn;
#[path = "moe_group_adaptive_packets/project_inner_fn.rs"]
mod project_inner_fn;
#[allow(unused_imports)]
use project_inner_fn::project_inner;
#[path = "moe_group_adaptive_packets/stage_gpu_wave_fn.rs"]
mod stage_gpu_wave_fn;
#[allow(unused_imports)]
use stage_gpu_wave_fn::consume_gpu_wave;
#[allow(unused_imports)]
use stage_gpu_wave_fn::stage_gpu_wave;
