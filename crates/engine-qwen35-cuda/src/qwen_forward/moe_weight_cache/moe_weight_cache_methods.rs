//! The `impl MoeWeightCache` blocks by responsibility: constructors, lookup, triplet and chunk admission, LRU
//! updates, shared and MTP composition, routed source fills, validation and teardown. Shared imports live here.

use super::{
    BoundExpert, CachedMoeMatrix, Cell, Context, Dense, DeviceBuffer, DeviceRef, EncodedWeight, Entry, Error,
    FixedMtpWeights, HashMap, LruIndex, MTP_DENSE_LIMIT, MTP_INPUT_WORKSPACE_BYTES, MTP_PACK_EXPERT_BANK_BYTES,
    MmqChunkAdmission, MmqChunkRequest, MmqFormat, MmqRoutingPolicy, MmqWeights, MmqWorkspace, ModelBinding,
    MoeExpertSelection, MoeExpertWeights, MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, MtpExpertPicks,
    MtpInputWorkspaceOwner, MtpKind, MtpKvClaim, MtpKvResident, MtpRole, MtpStepSite, PendingMtpKv, PreparedUpdates,
    Rc, RefCell, Result, RoutedFiniteOwner, RoutedSourceHealth, RoutedWorkspaceOwner, SharedTailRow,
    SharedWeightsRequest, SourceMatrix, WORKING_RESERVE, WeightCacheCounters, binding_error, driver_error, dual_layout,
    integer_iq3_triplet, oldest_weight, original_dual_layout, original_mmq_triplet, room_fits,
};

mod moe_cache_close_owners;
mod moe_cache_compose_shared_and_mtp;
mod moe_cache_lru_updates;
mod moe_cache_main_entry_routed_source;
mod moe_cache_matrix_and_mtp_lookup;
mod moe_cache_mmq_chunk_admission;
mod moe_cache_mmq_constructors;
mod moe_cache_shared_tail_constructors;
mod moe_cache_triplet_plan_upload;
mod moe_cache_validate_prepare_step;
