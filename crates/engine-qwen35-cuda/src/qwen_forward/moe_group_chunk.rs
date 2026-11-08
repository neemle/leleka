//! Genuine chunk FFN expert grouping: sorted expert lifetime, original slot combine.
//! Exact scalar Q8_1 arithmetic; this is not the tensorcore MMQ numerical profile.
use super::super::gr::{DetachedGrRead, GrStage};
use super::super::session::chunk::{ChunkFfnRow, QwenChunkTxn};
use super::*;
use leleka_cuda_driver::DownColumns;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_adaptive_packets.rs"]
mod adaptive_packets;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_prompt_finish.rs"]
mod prompt_finish;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use prompt_finish::NativePromptFinish;
#[path = "moe_mmq_chunk.rs"]
mod resident;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_resident_queue.rs"]
mod resident_queue;
#[path = "moe_mmq_slotpack.rs"]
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
#[path = "moe_layer0_pair.rs"]
mod layer0_pair;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_down_direct_gpu.rs"]
mod direct_gpu;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_adaptive.rs"]
mod adaptive;

#[path = "moe_group_chunk/impl_preparedmoerow.rs"]
mod impl_preparedmoerow;
pub(in crate::qwen_forward) use impl_preparedmoerow::ChunkFfnLayer;
#[allow(unused_imports)]
use impl_preparedmoerow::grouped_pairs;
#[path = "moe_group_chunk/bound_rows_fn.rs"]
mod bound_rows_fn;
#[path = "moe_group_chunk/execute_bound_fn.rs"]
mod execute_bound_fn;
#[allow(unused_imports)]
use execute_bound_fn::execute_bound;
#[path = "moe_group_chunk/project_group_fn.rs"]
mod project_group_fn;
#[allow(unused_imports)]
use project_group_fn::project_group;
#[path = "moe_group_chunk/project_group_direct_fn.rs"]
mod project_group_direct_fn;
#[path = "moe_group_chunk/project_group_shared_fns.rs"]
mod project_group_shared_fns;
#[allow(unused_imports)]
use project_group_direct_fn::project_group_direct;
#[path = "moe_group_chunk/project_group_source_fenced_fn.rs"]
mod project_group_source_fenced_fn;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use project_group_source_fenced_fn::project_group_source_fenced;
#[path = "moe_group_chunk/project_group_source_consumers_fn.rs"]
mod project_group_source_consumers_fn;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use project_group_source_consumers_fn::project_group_source_consumers;
#[path = "moe_group_chunk/direct_packets_fns.rs"]
mod direct_packets_fns;
#[path = "moe_group_chunk/ordered_down_refusal_fn.rs"]
mod ordered_down_refusal_fn;
#[allow(unused_imports)]
use ordered_down_refusal_fn::execute_direct_packets;
#[allow(unused_imports)]
use ordered_down_refusal_fn::finish_shared;
#[allow(unused_imports)]
use ordered_down_refusal_fn::finish_shared_queued;
#[allow(unused_imports)]
use ordered_down_refusal_fn::ordered_down_refusal;
#[allow(unused_imports)]
use ordered_down_refusal_fn::use_direct_packets;
#[allow(unused_imports)]
use ordered_down_refusal_fn::use_shared_tail;
#[allow(unused_imports)]
use ordered_down_refusal_fn::validate_packet_pairs;
#[path = "moe_group_chunk/finish_shared_with_fn.rs"]
mod finish_shared_with_fn;
#[allow(unused_imports)]
use finish_shared_with_fn::finish_shared_with;
#[allow(unused_imports)]
use finish_shared_with_fn::uses_adaptive;
