//! Selected adaptive resident queue / owned native CPU misses into real packets.
//! No coverage is published before completed transport and current-row checks.
use super::{
    ActualSlotPacket, ChunkFfnRow, CompletedCpuRow, Context, DeviceBuffer, DownOrigin, DownScope, DownSelection, Error,
    ModelBinding, MoeExpertSelection, MoeWeightCache, N, PacketGroupMembers, Pair, QwenChunkTxn, Rc, Result,
    RoutedGateUpQ8, Stage, binding_error, driver_error, resident_queue, validate_packet_pairs,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
use crate::qwen_forward::cpu_expert_miss::runtime_error;

#[path = "moe_group_adaptive_packets/adaptive_packet_projection.rs"]
mod adaptive_packet_projection;
#[allow(unused_imports)]
pub(super) use adaptive_packet_projection::project_adaptive_packets;
#[path = "moe_group_adaptive_packets/packet_plan.rs"]
mod packet_plan;
#[path = "moe_group_adaptive_packets/packet_wave.rs"]
mod packet_wave;
pub(super) use packet_wave::PacketWave;
#[path = "moe_group_adaptive_packets/packet_wave_projection.rs"]
mod packet_wave_projection;
#[allow(unused_imports)]
use packet_wave_projection::project_inner;
#[path = "moe_group_adaptive_packets/gpu_wave_staging.rs"]
mod gpu_wave_staging;
