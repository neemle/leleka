//! Genuine chunk FFN expert grouping: sorted expert lifetime, original slot combine.
//! Exact scalar Q8_1 arithmetic; this is not the tensorcore MMQ numerical profile.
use super::super::gr::{DetachedGrRead, GrStage};
use super::super::session::chunk::{ChunkFfnRow, QwenChunkTxn};
use super::{
    ActualDown, ActualSlotPacket, BindingIdentity, BoundExpert, CachedMoeMatrix, Cell, CompletedCpuRow, Context,
    DEVICE_PEAK, DeviceBuffer, DownOrigin, DownProvenance, DownScope, DownSelection, DriverError, Error,
    ExpertActivation, ExpertReady, FF, GrRole, K, LayerId, MatrixDims, MmqChunkRequest, ModelBinding,
    MoeExpertSelection, MoeExpertStage, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole, MoeWeightCache, N, PackedDown,
    QwenStepTxn, Rc, Result, RetainedDown, RoutedExperts, RoutedFormat, RoutedGateUpQ8, SharedTailRow, SourceMatrix,
    Stage, StepCuda, TokenLayer, TransportBuffer, admit_budget, binding_error, cached_mlp_down, download_f32,
    driver_error, dual_routed_format, execute_cuda_cached, launch_cached_projection, moe_down, validate_values,
};
#[cfg(test)]
use super::{
    DeclaredMatrix, DenseFormat, ExpertMatrix, ExpertRowRequest, InputBindingError, KarExpertSource, KarSourceError,
    MoeExpertBlock, ProjectionKind, ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape, ResidualReady,
};
use leleka_cuda_driver::DownColumns;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod adaptive_packets;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod prompt_finish;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use prompt_finish::NativePromptFinish;
mod resident;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod resident_queue;
mod resident_slotpack;

pub(in crate::qwen_forward) struct PreparedMoeRow {
    read: DetachedGrRead,
    route: RoutedExperts,
    weights: MoeExpertWeights,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Pair {
    row: usize,
    slot: usize,
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_group_inverse_preserves_row_slots_and_refuses_duplicate_experts() {
        let ids = [[7, 2, 3, 4, 5, 6, 8, 9, 10, 11], [11, 2, 7, 4, 5, 6, 8, 9, 10, 3]];
        let groups = grouped_pairs(&ids).unwrap();
        let mut inverse = [[None; K]; 2];
        for (expert, group) in groups.iter().enumerate() {
            for pair in group {
                assert!(inverse[pair.row][pair.slot].replace(expert as u32).is_none());
            }
        }
        for row in 0..2 {
            assert_eq!(inverse[row].map(Option::unwrap), ids[row]);
        }
        assert_eq!(groups[7], [Pair { row: 0, slot: 0 }, Pair { row: 1, slot: 2 }]);
        let mut duplicate = ids;
        duplicate[1][9] = duplicate[1][0];
        assert!(matches!(grouped_pairs(&duplicate), Err(Error::InvalidExpert)));
        let mut outside = ids;
        outside[0][0] = 512;
        assert!(matches!(grouped_pairs(&outside), Err(Error::InvalidExpert)));
        assert!(matches!(grouped_pairs(&[]), Err(Error::InvalidDimension)));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod layer0_pair;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod direct_gpu;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use direct_gpu::LoadedArms;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod adaptive;

mod prepared_moe_row;
pub(in crate::qwen_forward) use prepared_moe_row::ChunkFfnLayer;
#[allow(unused_imports)]
use prepared_moe_row::grouped_pairs;
mod bound_rows;
mod execute_bound;
#[allow(unused_imports)]
use execute_bound::execute_bound;
mod project_group;
#[allow(unused_imports)]
use project_group::{ExpertGroup, project_group};
mod packet_run_project_group_direct;
mod project_group_shared_fns;
mod project_group_source_consumers;
mod project_group_source_fenced;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use project_group_source_consumers::project_group_source_consumers;
mod direct_packets_fns;
mod ordered_down_refusal;
#[allow(unused_imports)]
use ordered_down_refusal::PacketGroupMembers;
#[allow(unused_imports)]
use ordered_down_refusal::finish_shared;
#[allow(unused_imports)]
use ordered_down_refusal::finish_shared_queued;
#[allow(unused_imports)]
use ordered_down_refusal::ordered_down_refusal;
#[allow(unused_imports)]
use ordered_down_refusal::use_direct_packets;
#[allow(unused_imports)]
use ordered_down_refusal::use_shared_tail;
#[allow(unused_imports)]
use ordered_down_refusal::validate_packet_pairs;
mod finish_shared_with;
#[allow(unused_imports)]
use finish_shared_with::RowTail;
#[allow(unused_imports)]
use finish_shared_with::finish_shared_with;
#[allow(unused_imports)]
use finish_shared_with::uses_adaptive;
