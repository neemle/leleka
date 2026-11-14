//! Selected adaptive resident queue / owned native CPU misses into real packets.
//! No coverage is published before completed transport and current-row checks.
use super::{
    ActualSlotPacket, ChunkFfnRow, CompletedCpuRow, Context, DeviceBuffer, DownOrigin, DownScope, DownSelection, Error,
    ModelBinding, MoeExpertSelection, MoeWeightCache, N, PacketGroupMembers, Pair, QwenChunkTxn, Rc, Result,
    RoutedGateUpQ8, Stage, binding_error, driver_error, resident_queue, validate_packet_pairs,
};
use crate::qwen_forward::cpu_expert_miss::runtime_error;

mod adaptive_packet_projection;
#[allow(unused_imports)]
pub(super) use adaptive_packet_projection::project_adaptive_packets;
mod packet_plan;
mod packet_wave;
pub(super) use packet_wave::PacketWave;
mod packet_wave_projection;
#[allow(unused_imports)]
use packet_wave_projection::project_inner;
mod gpu_wave_staging;
