//! Private experimental metadata. Neither a route nor a device-weight certificate.
use super::{Error, Result};
use sha2::{Digest, Sha256};

const LAYERS: usize = 48;
const EXPERTS: usize = 512;
const PAIRS: usize = LAYERS * EXPERTS;
pub(super) const HOST_CAP: usize = 16 * 1024 * 1024;
pub(super) const PROFILE_SHA: [u8; 32] = [
    0x8f, 0x59, 0xb4, 0xaa, 0x88, 0x73, 0x20, 0x9d, 0xff, 0x11, 0xc1, 0x1e, 0x37, 0xbc, 0xda, 0x95,
    0x29, 0xa1, 0x33, 0x5b, 0x72, 0x4a, 0x1a, 0xfe, 0xea, 0x37, 0xbf, 0x63, 0x88, 0x97, 0x5b, 0xaf,
];
pub(super) struct RankedProfile {
    pairs: Vec<(u16, u16)>,
}
#[derive(Clone, Copy)]
pub(super) struct ProfileLimits {
    pub(super) main_cap: usize,
    pub(super) allocated: usize,
    pub(super) device_budget: usize,
    pub(super) physical_free: usize,
    pub(super) working_reserve: usize,
    pub(super) window_spill: usize,
}
pub(super) struct PrefixPlan {
    pub(super) prefix: usize,
    pub(super) charged_bytes: usize,
    pub(super) spill_reserve: usize,
    #[cfg(test)]
    pub(super) largest_triplet: usize,
    selected: Vec<bool>,
}
pub(super) struct PinnedPool {
    pub(super) plan: PrefixPlan,
    pub(super) loaded_matrices: usize,
    pub(super) shared: Option<SharedPermanentPool>,
    #[cfg(test)]
    pub(super) metadata_bytes: usize,
    pub(super) main_slot_limit: usize,
    #[cfg(test)]
    pub(super) fixed_resident_upload_bytes: u64,
    #[cfg(test)]
    pub(super) fixed_resident_read_bytes: u64,
    pub(super) pinned_hits: u64,
    pub(super) spill_hits: u64,
    pub(super) spill_misses: u64,
    pub(super) preload_read_bytes: u64,
    pub(super) preload_upload_bytes: u64,
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct ProfileWitness {
    pub(crate) main_slot_limit: usize,
    pub(crate) fixed_resident_upload_bytes: u64,
    pub(crate) spill_bytes: usize,
    pub(crate) post_preload_read_bytes: u64,
    pub(crate) post_preload_upload_bytes: u64,
    pub(crate) prefix: usize,
    pub(crate) pinned_bytes: usize,
    pub(crate) spill_reserve: usize,
    pub(crate) largest_triplet: usize,
    pub(crate) metadata_bytes: usize,
    pub(crate) pinned_hits: u64,
    pub(crate) spill_hits: u64,
    pub(crate) spill_misses: u64,
    pub(crate) preload_read_bytes: u64,
    pub(crate) preload_upload_bytes: u64,
}

#[cfg(test)]
#[path = "cache_profile_sdet.rs"]
mod sdet;

// Genuine descriptor list supplied only by the separate bound constructor.
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;
pub(super) const SHARED_MAX_BYTES: usize = 212_828_160;
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoleTraffic {
    pub(crate) hits: u64,
    pub(crate) fills: u64,
    pub(crate) source_read_bytes: u64,
    pub(crate) upload_bytes: u64,
    pub(crate) evictions: u64,
    pub(crate) eviction_bytes: u64,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedPermanentWitness {
    pub(crate) descriptors: usize,
    pub(crate) bytes: usize,
    /// Routed Gate/Up/Down, then shared Gate/Up/Down/scalar.
    pub(crate) roles: [RoleTraffic; 7],
    pub(crate) preload_roles: [RoleTraffic; 7],
    pub(crate) request_roles: [RoleTraffic; 7],
    pub(crate) inclusive_hits: u64,
    pub(crate) inclusive_misses: u64,
    pub(crate) inclusive_source_read_bytes: u64,
    pub(crate) inclusive_upload_bytes: u64,
    pub(crate) inclusive_eviction_bytes: u64,
    pub(crate) successful_bytes_reconcile: bool,
}
pub(super) struct SharedPermanentPool {
    descriptors: Vec<[MoeWeightDescriptor; 4]>,
    pub(super) bytes: usize,
    pub(super) roles: [RoleTraffic; 7],
    pub(super) preload_roles: [RoleTraffic; 7],
    pub(super) baseline: [u64; 5],
}
#[cfg(test)]
#[path = "cache_shared_permanent_sdet.rs"]
mod shared_permanent_sdet;
#[derive(Clone, Copy)]
pub(crate) struct LearnedMainWitness {
    pub(crate) routed_matrices: usize,
    pub(crate) routed_bytes: usize,
    pub(crate) shared_matrices: usize,
    pub(crate) shared_bytes: usize,
    pub(crate) main_bytes: usize,
    pub(crate) main_slot_limit: usize,
    pub(crate) metadata_bytes: usize,
    pub(crate) historical_prefix: usize,
    pub(crate) historical_routed_preload_bytes: usize,
    pub(crate) age: u64,
}

#[cfg(test)]
#[path = "cache_learned_main_sdet.rs"]
mod learned_main_sdet;

#[path = "cache_profile/impl_rankedprofile.rs"]
mod impl_rankedprofile;
#[path = "cache_profile/impl_sharedpermanentpool.rs"]
mod impl_sharedpermanentpool;
#[allow(unused_imports)]
pub(super) use impl_sharedpermanentpool::remaining_shared_main;
#[allow(unused_imports)]
pub(super) use impl_sharedpermanentpool::learned_main_slot_bound;
