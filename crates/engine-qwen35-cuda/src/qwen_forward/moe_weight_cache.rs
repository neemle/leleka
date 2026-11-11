//! Actor-owned immutable encoded weights. Recurrence/checkpoints never own this cache.
use super::contract::{Error, Result};
use super::qsa_index::{binding_error, driver_error};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole, MoeWeightDescriptor, MtpKind,
    MtpRole,
};
use leleka_cuda_driver::{
    Context, DeviceBuffer, DeviceRef, MmqFormat, MmqWeights, MmqWorkspace, MtpInputWorkspace, RoutedFiniteStage,
    RoutedGroupWorkspace, RoutedStageFiniteGuard,
};
use std::cell::{Cell, RefCell};
#[path = "moe_weight_cache/cache_requests.rs"]
mod cache_requests;
#[path = "mtp_kv_resident.rs"]
mod mtp_kv_resident;
pub(in crate::qwen_forward) use super::bound_expert::BoundExpert;
pub(in crate::qwen_forward) use cache_requests::{
    FixedMtpWeights, MmqChunkRequest, MtpExpertPicks, MtpStepSite, PendingMtpKv, SharedTailRow,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use cache_requests::{SharedWeightsRequest, SourceMatrix};
use mtp_kv_resident::{MtpKvClaim, MtpKvResident};
#[path = "cache_lru_index.rs"]
mod cache_lru_index;
use cache_lru_index::{LruIndex, PreparedUpdates};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_ephemeral_routed.rs"]
mod cache_ephemeral_routed;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_original_prompt.rs"]
mod cache_original_prompt;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_profile.rs"]
mod cache_profile;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_profile_fill.rs"]
mod cache_profile_fill;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_routed_outputs.rs"]
mod cache_routed_outputs;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_strata_adaptive.rs"]
mod cache_strata_adaptive;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use cache_original_prompt::PromptWeightOwners;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use cache_original_prompt::{PREFILL_STREAM_OVERRIDE, set_span_cache_override};
pub(crate) use cache_profile::{LearnedMainWitness, SharedPermanentWitness};
pub(crate) use cache_strata_adaptive::AdaptiveWitness;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_original_verify.rs"]
mod cache_original_verify;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use cache_ephemeral_routed::{TripletLoanRequest, observe_cancel};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use cache_original_verify::SharedKeys;
use std::collections::HashMap;
use std::rc::Rc;

pub(crate) const WORKING_RESERVE: usize = 128 * 1024 * 1024;
const MAIN_LIMIT: usize = 24 * 1024 * 1024 * 1024;
const MTP_DENSE_LIMIT: usize = 116_099_072;
/// The pinned MTP pack's expert bank (`pack.expert_bank`): the draft layer's 256 routed experts, uploaded once at
/// construction.
const MTP_PACK_EXPERT_BANK_BYTES: usize = 707_788_800;

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct WeightCacheCounters {
    pub hits: u64,
    pub misses: u64,
    pub read_bytes: u64,
    pub upload_bytes: u64,
    pub eviction_bytes: u64,
}
// One allocation per actual descriptor. Dual storage is shared by native and
// experimental MMQ consumers; the native logical extent never exposes a view.
enum EncodedWeight<'ctx> {
    /// A shared handle: the verify window's assembly holds the shared-expert and router tensors in place across
    /// requests, so an evicted entry's memory outlives the cache's book while a held assembly still has it.
    Raw(DeviceRef<'ctx>),
    Dual(MmqFormat, MmqWeights<'ctx>),
}
#[derive(Clone, Copy)]
pub(super) enum CachedMoeMatrix<'a, 'ctx> {
    Raw(&'a DeviceBuffer<'ctx>),
    Dual(MmqFormat, &'a MmqWeights<'ctx>),
}
struct Entry<'ctx> {
    weight: EncodedWeight<'ctx>,
    charged_bytes: usize,
    age: u64,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum MmqRoutingPolicy {
    Existing,
    NativeIntegerIq3,
}
/// Cache-minted, opaque prelaunch admission. Bound to the actual immutable
/// cache policy/owner; it contains no device views or caller-selected formats.
pub(super) struct MmqChunkAdmission {
    owner: Rc<()>,
    policy: MmqRoutingPolicy,
    original_prompt: bool,
}
struct Dense<'ctx> {
    role: MtpRole,
    kind: MtpKind,
    rows: usize,
    columns: usize,
    buffer: Rc<DeviceBuffer<'ctx>>,
    f32: Option<Box<[f32]>>,
}
/// Actor-owned completion guard, never a row/origin or weight certificate.
/// Cache admission supplies the actual binding/context; a scope retains a clone
/// before immutable weight loans and each scan has an exclusive mutable lease.
pub(in crate::qwen_forward) struct RoutedFiniteOwner<'ctx> {
    context: &'ctx Context<'ctx>,
    guard: RefCell<Option<RoutedStageFiniteGuard<'ctx>>>,
    failed: Cell<bool>,
}

/// Fixed transport storage, not a weight, source or causal-row certificate.
/// Cache admission authenticates Context/binding; the actual group acquires a
/// disjoint exclusive scratch loan before borrowing immutable matrix storage.
pub(in crate::qwen_forward) struct RoutedWorkspaceOwner<'ctx> {
    context: &'ctx Context<'ctx>,
    workspace: RefCell<Option<RoutedGroupWorkspace<'ctx>>>,
    failed: Cell<bool>,
}

/// Model-bound fixed MTP input transport, separate from immutable dense weights.
/// Exclusive actor-owned original-kernel resident queue storage.
pub(in crate::qwen_forward) struct RoutedResidentOwner<'ctx> {
    context: &'ctx Context<'ctx>,
    workspace: RefCell<Option<leleka_cuda_driver::RoutedResidentQueue<'ctx>>>,
    failed: Cell<bool>,
    #[cfg(test)]
    completions: Cell<u64>,
}

/// Model-bound fixed MTP input transport, separate from immutable dense weights.
/// Every actual role remains acquired by mtp_matrix at its original stage.
const MTP_INPUT_WORKSPACE_BYTES: usize = 197_492;
pub(in crate::qwen_forward) struct MtpInputWorkspaceOwner<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    workspace: RefCell<Option<MtpInputWorkspace<'ctx>>>,
    failed: Cell<bool>,
}

pub(crate) struct MoeWeightCache<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    main: HashMap<MoeWeightDescriptor, Entry<'ctx>>,
    main_bytes: usize,
    lru: Option<LruIndex>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pinned: Option<cache_profile::PinnedPool>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    learned_main: bool,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    learned_metadata_bytes: usize,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    adaptive: Option<cache_strata_adaptive::AdaptiveCache<'ctx>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    cpu_miss: Option<Rc<RefCell<super::cpu_expert_miss::CpuMissWorkspace>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    routed_outputs: Option<Rc<cache_routed_outputs::RoutedOutputBank<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    ephemeral_routed: Option<Rc<RefCell<cache_ephemeral_routed::EphemeralRoutedOwner<'ctx>>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    adaptive_shared: Option<cache_profile::SharedPermanentPool>,
    age: u64,
    /// The entries a held decode graph set reads in place, and how many of them were freed (`window_pins.rs`).
    window_pins: RefCell<window_pins::WindowPins>,
    raw_evictions: Cell<u64>,
    failed: Cell<bool>,
    bank: Option<Rc<DeviceBuffer<'ctx>>>,
    dense: Vec<Dense<'ctx>>,
    counters: WeightCacheCounters,
    mtp_hits: Cell<u64>,
    mmq_workspace: Option<MmqWorkspace<'ctx>>,
    mmq_policy: MmqRoutingPolicy,
    original_prompt_mmq: bool,
    mmq_owner: Rc<()>,
    mtp_kv: RefCell<Option<MtpKvResident<'ctx>>>,
    mtp_experts: RefCell<Option<super::mtp_experts::fixed_workspace::MtpExpertWorkspace<'ctx>>>,
    target_shared: Option<super::shared_expert_workspace::TargetSharedWorkspace<'ctx>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_prefill: Option<RefCell<super::moe_prefill_batch::MoePrefillResources<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    original_prompt_device: Option<leleka_cuda_driver::OriginalMoePromptDevice<'ctx>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    original_expert_bank: Option<Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    original_copy_schedule: Option<leleka_cuda_driver::OriginalMmqCopySchedule<'ctx>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    original_prompt_metadata_bytes: usize,
    /// One bit per (layer, routed expert) of `original_expert_bank` whose three encoded matrices passed the
    /// whole finite admission (`mapped_span`). The bank bytes are immutable for its lifetime, so a later
    /// chunk resolves the same expert's spans without rescanning ~2.3 MB per expert on the host.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    original_finite_experts: [u64; 48 * 512 / 64],
    /// `LELEKA_PREFILL_MOE_SPAN_CACHE`: the resolved bank spans and formats of every admitted (layer, expert), keyed
    /// like `original_finite_experts`
    /// and valid for the same bank (its address is kept); a later chunk takes them without re-walking the binding
    /// (descriptors, bank spans).
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    original_span_cache:
        (usize, Vec<Option<([leleka_model_format::qwen4exp::ResidentExpertBankSpan; 3], [MmqFormat; 3])>>),
    /// `LELEKA_ORIGINAL_SERVE_SEED`: routed rows per (layer, expert) the prompt chunks produced, collected from the
    /// host
    /// route counts the MoE stage already reads (no device work); `None` while no capture is requested.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    prompt_routing: Option<(Vec<f32>, f32)>,
    routed_finite: Option<Rc<RoutedFiniteOwner<'ctx>>>,
    routed_workspace: Option<Rc<RoutedWorkspaceOwner<'ctx>>>,
    routed_resident: Option<Rc<RoutedResidentOwner<'ctx>>>,
    mtp_input_workspace: Option<Rc<MtpInputWorkspaceOwner<'ctx>>>,
    #[cfg(test)]
    mtp_input_completions: Cell<u64>,
    #[cfg(test)]
    shared_tail_witness: Cell<u64>,
    #[cfg(test)]
    lru_witness: Cell<(u64, u64, u64)>,
    #[cfg(test)]
    mmq_dispatch_witness: Cell<(u64, u64, u64)>,
    #[cfg(test)]
    mmq_triplet_witness: Cell<(u64, u64, u64)>,
}

#[cfg(test)]
mod cache_policy_sdet {
    use super::{MoeWeightCache, MoeWeightDescriptor, oldest_weight, room_fits};
    use std::collections::HashMap;

    #[test]
    fn leaving_the_pinned_mtp_expert_bank_out_saves_exactly_the_bank() {
        // the RT-directory serve path never reads the pack's expert bank: its 675 MiB are not charged, the dense roles
        // still are
        assert_eq!(MoeWeightCache::mtp_pack_charge(true) - MoeWeightCache::mtp_pack_charge(false), 707_788_800);
        assert_eq!(MoeWeightCache::mtp_pack_charge(false), 116_099_072);
        assert_eq!(707_788_800 % (1 << 20), 0, "675 MiB");
    }

    #[test]
    fn warmed_slotpack_peak_cannot_spend_independent_working_reserve() {
        // Actual64-row ten-slot packets + shared activations + scalar2MiB peak.
        // These literal independent byte extents exercise the real predicate;
        // they do not manufacture a Context or claim real GPU eviction.
        let peak = 64 * (102_400 + 10_240) + 2_097_152;
        assert_eq!(peak, 9_306_112);
        let budget = 30_064_771_072;
        let warmed = budget - 134_217_728;
        let main = 23_000_000_000;
        assert!(room_fits(warmed, budget, main, 0));
        assert!(!room_fits(warmed, budget, main, peak));
        assert!(!room_fits(warmed - peak + 1, budget, main - peak + 1, peak));
        assert!(room_fits(warmed - peak, budget, main - peak, peak));
    }

    #[test]
    fn reserve_capacity_overflow_and_exact_lru_descriptor_are_enforced() {
        // Independent policy literals: 128 MiB scratch and 24 GiB main LRU.
        // These cases call the real admission predicate, without a fake CUDA
        // context or a manufactured verified model capability.
        assert_room_fits_cases();

        assert_eq!(oldest_weight(std::iter::empty()), None);
        let (routed, keys) = closed_matrix_keys();
        assert_lru_picks_the_oldest_whole_descriptor(routed, keys);
    }

    fn assert_room_fits_cases() {
        for (allocated, budget, main, extra, expected) in [
            (0, 134_217_728, 0, 0, true),
            (0, 134_217_727, 0, 0, false),
            (1024, 134_218_752, 0, 0, true),
            (1024, 134_218_751, 0, 0, false),
            (1024, 134_219_264, 512, 512, true),
            (1024, 134_219_263, 512, 512, false),
            (25_769_803_776, 25_904_021_504, 25_769_803_776, 0, true),
            (25_769_803_775, 25_904_021_504, 25_769_803_775, 1, true),
            (25_769_803_775, usize::MAX, 25_769_803_775, 2, false),
            (0, usize::MAX, 25_769_803_776, 1, false),
            // Other retained allocations consume the same operator budget.
            (30_064_771_072, 30_064_771_072, 25_769_803_776, 0, false),
            // Distinct overflow stages must all refuse, rather than wrap.
            (usize::MAX, usize::MAX, 0, 1, false),
            (usize::MAX, usize::MAX, 0, 0, false),
            (0, usize::MAX, usize::MAX, 1, false),
        ] {
            assert_eq!(
                room_fits(allocated, budget, main, extra),
                expected,
                "allocated={allocated} budget={budget} main={main} extra={extra}"
            );
        }
    }

    // Literal closed matrix geometries. These are only cache metadata;
    // they do not bypass binding identity, descriptor or retained-FD checks.
    fn closed_matrix_keys() -> (MoeWeightDescriptor, [MoeWeightDescriptor; 9]) {
        let routed = MoeWeightDescriptor {
            layer: 12,
            expert: Some(257),
            role: 0,
            raw_kind: 21,
            columns: 2560,
            rows: 640,
            bytes: 704_000,
        };
        let keys = [
            routed,
            MoeWeightDescriptor { layer: 13, ..routed },
            MoeWeightDescriptor { expert: Some(0), ..routed },
            MoeWeightDescriptor { expert: Some(511), ..routed },
            MoeWeightDescriptor { role: 1, ..routed },
            MoeWeightDescriptor { raw_kind: 18, bytes: 627_200, ..routed },
            MoeWeightDescriptor { expert: None, raw_kind: 13, bytes: 1_126_400, ..routed },
            MoeWeightDescriptor { role: 2, raw_kind: 42, columns: 640, rows: 2560, bytes: 460_800, ..routed },
            MoeWeightDescriptor { expert: None, role: 3, raw_kind: 30, rows: 1, bytes: 5120, ..routed },
        ];
        (routed, keys)
    }

    fn assert_lru_picks_the_oldest_whole_descriptor(routed: MoeWeightDescriptor, keys: [MoeWeightDescriptor; 9]) {
        let mut ages: HashMap<_, _> = keys.into_iter().enumerate().map(|(i, key)| (key, (i + 1) as u64)).collect();
        assert_eq!(ages.len(), 9);
        assert_eq!(oldest_weight(ages.iter().map(|(key, age)| (*key, *age))), Some(routed));
        // A route reorder that selects the same actual expert reuses its key.
        assert_eq!(ages.insert(routed, 20), Some(1));
        assert_eq!(ages.len(), 9);
        assert_eq!(oldest_weight(ages.iter().map(|(key, age)| (*key, *age))), Some(keys[1]));
        assert_eq!(ages.insert(keys[1], 21), Some(2));
        assert_eq!(oldest_weight(ages.iter().map(|(key, age)| (*key, *age))), Some(keys[2]));
        // Selection returns the complete original descriptor, including a
        // shared scalar role, and never just a route slot or expert number.
        assert_eq!(oldest_weight([(keys[7], 9), (keys[8], 1), (keys[3], 8)].into_iter()), Some(keys[8]));
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct RoutedSourceHealth<'cache, 'ctx> {
    binding: &'cache BindingIdentity,
    context: &'ctx Context<'ctx>,
    failed: &'cache Cell<bool>,
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_original_mtp_weights.rs"]
mod original_mtp_weights;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use original_mtp_weights::{MtpHeadSources, RetainedOriginalMtpWeights};

mod validate_ranked_profile;
#[allow(unused_imports)]
// pinning and the epoch are read by the decode graph reuse, which the stack does not wire yet
#[allow(dead_code)]
mod window_pins;
use validate_ranked_profile::dual_layout;
#[allow(unused_imports)]
use validate_ranked_profile::integer_iq3_triplet;
#[allow(unused_imports)]
pub(super) use validate_ranked_profile::oldest_weight;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use validate_ranked_profile::original_dual_layout;
#[allow(unused_imports)]
use validate_ranked_profile::original_mmq_triplet;
#[allow(unused_imports)]
pub(super) use validate_ranked_profile::room_fits;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
pub(crate) use validate_ranked_profile::validate_ranked_profile;
mod moe_cache_routed_owners;
mod moe_weight_cache_methods;
mod routed_source_health;
mod routed_workspace_owner;
