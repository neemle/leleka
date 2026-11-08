//! Literal Strata adaptive policy metadata; never a device or completion certificate.
//! Provenance: attested generate.cpp 14cf46dc (serve adapt/apply_pending).
use super::cache_profile::{HOST_CAP, PrefixPlan, ProfileLimits, RankedProfile};
use super::{Error, Result};
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;

pub(super) const LAYERS: usize = 48;
pub(super) const EXPERTS: usize = 512;
const CELLS: usize = LAYERS * EXPERTS;
pub(super) const ADAPT_EVERY: u64 = 4;
pub(super) const ADAPT_SWAPS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Swap {
    pub(super) gain: f32,
    pub(super) layer: u32,
    pub(super) incoming: u32,
    pub(super) outgoing: u32,
    pub(super) slot: usize,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    pub(super) keys: [MoeWeightDescriptor; 3],
    pub(super) bytes: usize,
}
/// What an adaptive policy is sized from: the profile ranking, the first-expert descriptors of every layer and the
/// memory limits it must fit.
#[derive(Clone, Copy)]
pub(super) struct AdaptiveSizing<'profile> {
    pub(super) profile: &'profile RankedProfile,
    pub(super) template: [[MoeWeightDescriptor; 3]; LAYERS],
    pub(super) limits: ProfileLimits,
}
/// All storage is bounded and reserved before any numeric/device consumer.
/// `resident` names metadata slots only. The cache adapter must separately own
/// the genuine whole weight buffers; no caller receives a raw slot capability.
pub(super) struct AdaptivePolicy {
    usage: Vec<f32>,
    resident: Vec<i32>,
    slots: Vec<Slot>,
    candidates: Vec<(f32, u32)>,
    victims: Vec<(f32, u32)>,
    ranked: Vec<Swap>,
    pending: Vec<Swap>,
    rounds: u64,
    template: [[MoeWeightDescriptor; 3]; LAYERS],
    charged_bytes: usize,
    metadata_bytes: usize,
}

#[cfg(test)]
#[path = "cache_strata_adaptive_sdet.rs"]
mod tests;

use super::{CachedMoeMatrix, WORKING_RESERVE, binding_error, driver_error};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole,
};
use leleka_cuda_driver::{CompletedOwnedCopy, Context, DeviceBuffer, OwnedCopyPoll, PendingOwnedCopy};

struct Transfer<'ctx> {
    swap: Swap,
    pending: Option<PendingOwnedCopy<'ctx>>,
    complete: Option<CompletedOwnedCopy<'ctx>>,
}
/// Actor-confined actual triplet slots. Three genuine whole raw buffers replace
/// Strata's single arena allocation; no fabricated subspan or Dual owner.
pub(super) struct AdaptiveCache<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    policy: AdaptivePolicy,
    buffers: Vec<Option<[DeviceBuffer<'ctx>; 3]>>,
    transfers: Vec<Transfer<'ctx>>,
    failed: bool,
    uploads: u64,
    swaps: u64,
    swap_uploads: u64,
    occurrences: u64,
    hits: u64,
    misses: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdaptiveWitness {
    pub(crate) initial_slots: usize,
    pub(crate) resident_slots: usize,
    pub(crate) pending_swaps: usize,
    pub(crate) verified_windows: u64,
    pub(crate) routed_occurrences: u64,
    pub(crate) resident_occurrences: u64,
    pub(crate) cpu_occurrences: u64,
    pub(crate) preload_upload_bytes: u64,
    pub(crate) completed_swap_upload_bytes: u64,
    pub(crate) completed_swaps: u64,
    pub(crate) raw_slot_bytes: usize,
}

#[path = "cache_strata_adaptive/reserve_fn.rs"]
mod reserve_fn;
#[allow(unused_imports)]
use reserve_fn::blob_bytes;
#[allow(unused_imports)]
use reserve_fn::cell;
#[allow(unused_imports)]
use reserve_fn::reserve;
#[path = "cache_strata_adaptive/impl_adaptivecache.rs"]
mod impl_adaptivecache;
#[path = "cache_strata_adaptive/transfer_metadata_bound_fn.rs"]
mod transfer_metadata_bound_fn;
#[allow(unused_imports)]
pub(super) use transfer_metadata_bound_fn::transfer_metadata_bound;
