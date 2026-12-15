//! The VRAM expert tier of the Original serve path: generate.cpp R4 / R4.2 (`--expert-cache auto|N`,
//! `--expert-cache-per-layer`, `--expert-profile`), the window's GPU/PCIe/CPU split of
//! expert_source.cpp `expert_pool_dispatch_multi` (plan v0.3 P6), the serve loop's adaptive tier
//! (`adapt` every `--adapt-every` rounds, `apply_pending`) and the prompt path's slot loan and refill.
//!
//! * **Placement.** The cache (`OriginalExpertCache`) is sized and opened by `original_cache_startup::open`
//!   (the literal auto/explicit sizing, the profile-sized slots and the 3/4 retry) after every other owner
//!   of the stack, then filled from the profile in rank order through the registered model bank, one
//!   blocking copy per admitted pair, and slot 0 is read back and compared (generate.cpp 2949..2985).
//! * **Window split** (`split_group`). On a layer group's own routed ids: distinct experts in routing
//!   order; a resident one is a VRAM group, and of the missed ones the last `nmiss * pcie_num >> 8` (at
//!   most the group's staging blobs, at most 64) are staged over PCIe; the rest are the CPU's. The plan is
//!   published before the CPU starts, so the GPU computes its share while the pool computes the misses.
//! * **Adaptive tier** (`choose_swaps`). Routed counts per (layer, expert); every `adapt_every` rounds, per
//!   layer, the most-routed missing experts (count >= 2) replace the least-routed resident ones while the
//!   gain is at least 1.5, the best `adapt_swaps` overall, then every count decays by 0.7. A swapped-out
//!   expert is a miss at once, the new one resident once its copy has landed (`apply_pending`).
//! * **Prompt loan.** With a profile (and unless disabled) the prompt path borrows the cache's last slots
//!   for its buffers when the configured chunk fits with 128 slots to spare; the unlent prefix still serves
//!   prompt-path hits, and every lent slot is refilled from the bank before the first window reads.
//!
//! GPU experts round differently from the CPU's (bench/results/2026-09-27-cache-parity: 95-98 % same top-1,
//! equal perplexity); a reply with the cache on can differ slightly from one without it. Off by default for a model
//! with native CPU expert kernels; a model without them gets the tier on by default (`cpuless_model`).
use super::{
    contract::{Error, Result},
    moe_weight_cache::MoeWeightCache,
    original_cache_startup::{self, OriginalCacheOptions, OriginalRankedExperts},
    original_serve_pool::{CpuExpertPool, OriginalServePool},
    original_serve_seed::SwapSources,
    original_serve_verifier::driver_error,
};
use crate::model_binding::weight_binding::{ModelBinding, RoutedShape};
use crate::settings::EnvSource;
use leleka_cuda_driver::{
    Context, MappedExpertBank, ORIGINAL_VERIFY_MAX_PCIE_FETCHES, OriginalExpertCache, OriginalGpuStream,
    OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyGpuPlan, OriginalVerifyPcieSource,
};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use std::{
    path::PathBuf,
    rc::Rc,
    sync::atomic::{AtomicU32, Ordering},
};

/// The Flash-Next counts the unit tests of this tier pin; the tier itself takes layers, experts and experts per token
/// from the bound model (`ResidencyState::shape`).
#[cfg(test)]
const LAYERS: usize = 48;
#[cfg(test)]
const EXPERTS: usize = 512;
/// expert_source.cpp `kMaxWindowEntries`.
const MAX_WINDOW_ENTRIES: usize = 128;
/// generate.cpp: a loan keeps at least this many slots for the decode tier.
const LOAN_FLOOR: usize = 128;

/// **EXPERIMENTAL, changes the output** (upstream `STRATA_ROUTE_TAIL_SKIP`):
/// `LELEKA_ROUTE_TAIL_SKIP=N` (1..=9, unset or 0 = off): a missed expert that every token of the window routes at rank
/// `N` or
/// lower (the rank of the router's descending top-10, 0 = the heaviest) is neither copied over PCIe nor computed on
/// the CPU;
/// its contribution is zero and the other weights are not renormalised. Off while at least
/// `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED`
/// percent (default 90) of the experts are in VRAM. Not a default of any profile until its own quality gate passes.
const TAIL_UNRESOLVED: u32 = u32::MAX;
static TAIL_SKIP_RANK: AtomicU32 = AtomicU32::new(TAIL_UNRESOLVED);

/// generate.cpp `--pcie-mode auto|dma|kernel` (`direct`, the mapped arena, is not ported): how a window stages its
/// PCIe share. `Auto` is DMA on the copy stream (job 981/982, RTX 5090, 6 prompts x 2 passes: +16 % static and +12-15 %
/// adaptive over the copy kernel, which generate.cpp makes its default); `kernel` is the in-graph copy kernel,
/// available
/// wherever the expert source has device aliases (a registered resident bank).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PcieMode {
    Auto,
    Dma,
    Kernel,
}

/// The operator's choices for the VRAM expert tier. `off()` is the default and keeps the all-CPU pool.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExpertTierConfig {
    /// `--expert-cache`: 0 off, -1 auto (free VRAM less the reserves), N slots. A profile with 0 means auto.
    pub(crate) slots: i32,
    /// `--expert-cache-per-layer` (R4.2g).
    pub(crate) per_layer: bool,
    /// `--expert-profile P` (a `tools/make_profile.py` STRP file).
    pub(crate) profile: Option<PathBuf>,
    /// `--vram-reserve-mib` (700).
    pub(crate) reserve_mib: usize,
    /// Port: the per-request verifier (bank, canonical GDN image, eight window graphs and the commit graph)
    /// is assembled for every decode phase, after the cache; auto sizing keeps this much more free for it.
    pub(crate) decode_reserve_mib: usize,
    /// `--pcie-frac` (0.45 here; generate.cpp's default is 0.55; 1 for a model without CPU expert kernels): the share
    /// of a group's missed experts staged over PCIe (by the copy kernel or DMA, `pcie_mode`). Only used while the tier
    /// is on.
    pub(crate) pcie_frac: f64,
    /// `pcie_frac` was set by the operator. Unset, a pageable (low-RAM, file-mapped) bank stages nothing over PCIe:
    /// its misses would be DMA'd from pageable pages (job report: 6.7 vs 10-12 tok/s on the 3080 laptop). That holds
    /// only where the CPU can compute them (`cpu_expert_tier`).
    pub(crate) pcie_frac_set: bool,
    /// `slots` was set by the operator (0 included: the tier off).
    pub(crate) slots_set: bool,
    /// The served model has native CPU expert kernels (`KernelSet::cpu_expert_tier`, `for_kernel_set`): a missed expert
    /// may be computed on the CPU.
    pub(crate) cpu_expert_tier: bool,
    /// `--pcie-mode` (auto).
    pub(crate) pcie_mode: PcieMode,
    /// EXPERIMENTAL, opt-in (`LELEKA_ORIGINAL_SERVE_PCIE_AUTO=on`, default `None` = off; placement class): Strata's
    /// `PcieAuto` moves the PCIe share from the CPU pool's measured speed after the first decode windows, with
    /// `pcie_frac` as its start value. `Some(link GB/s)` (`_PCIE_LINK_GBPS`, default 47.5) is the host-to-device
    /// bandwidth it balances the pool against. See `strata_pcie_auto`.
    pub(crate) strata_pcie_auto: Option<f64>,
    /// `--adapt-every` (4) and `--adapt-swaps` (96); either 0 turns the adaptive tier off.
    pub(crate) adapt_every: u32,
    pub(crate) adapt_swaps: u32,
    pub(crate) adapt_tuning: AdaptTuning,
    /// `!--no-prefill-borrow` (the loan is taken only with a profile, as in the Original).
    pub(crate) prefill_borrow: bool,
    /// `--resident-budget-gib` over the low-RAM file-mapped bank (0: off): see `pin_resident_complement`.
    pub(crate) resident_budget_gib: f64,
    /// EXPERIMENTAL, port-only (`LELEKA_ORIGINAL_SERVE_SEED`): at the end of each request's prompt phase the experts
    /// the
    /// prompt's own prefill routed to replace the least-routed resident ones, in one batch of at most this many swaps
    /// (0: off). Default when the configuration comes from the environment: `DEFAULT_SEED_SWAPS` (on);
    /// `ExpertTierConfig::off()` keeps 0. See `original_serve_seed`.
    pub(crate) seed_swaps: usize,
    /// `_SEED_KEEP`: routed-row credit given to every resident expert when ranking the seed's swaps (the blend with the
    /// starting profile; 0 = the prompt's counts alone).
    pub(crate) seed_keep: f32,
    /// `_SEED_USAGE`: the prompt's counts, times this, are added to the adaptive tier's routed counts after the seed
    /// (0 = the adaptive counts start empty, as without the seed).
    pub(crate) seed_usage: f32,
    /// `_SEED_DECAY`: at each prompt chunk the earlier chunks' counts are multiplied by this (1 = a plain sum over the
    /// prompt, 0 = the last chunk alone): the end of a long prompt predicts the answer better than its beginning.
    pub(crate) seed_decay: f32,
    /// EXPERIMENTAL, off by default (0 = no cap; placement-class change, no quality gate yet). `_SEED_MAX_ROWS`: no
    /// seed for a prompt whose prefill routed more than this many rows through the experts. The
    /// prompt's top experts cover only 9-10 % of the decode routing at 16k tokens, and a
    /// 100k+ prompt
    /// replaces a good starting set with a worse one.
    pub(crate) seed_max_rows: usize,
    /// Test override of the profile's `placement.expert_residency` (`LELEKA_ORIGINAL_SERVE_EXPERT_RESIDENCY`).
    pub(crate) residency_override: Option<leleka_cuda_driver::ExpertResidency>,
    /// Test override of the profile's `placement.warm_rate_mib_s` (`LELEKA_ORIGINAL_SERVE_WARM_MIB_S`).
    pub(crate) warm_rate_override_mib_s: Option<u32>,
    /// The operator's model profile file (`LELEKA_ORIGINAL_SERVE_MODEL_PROFILE`): preferred over the shipped profiles
    /// when the placement is chosen for the measured host.
    pub(crate) model_profile: Option<PathBuf>,
}
/// VRAM the per-request verifier (bank, canonical GDN image, window graphs, commit graph) takes at the start of a
/// decode phase,
/// after the expert cache: 1,077 MiB free before it, 563 after (5090, `DBG vram` lines of `runs/speedtrain-ab`).
pub(crate) const VERIFIER_ASSEMBLY_MIB: usize = 514;
/// The lowest free VRAM vanilla Strata 0.2.6 runs with at 256k (315 MiB after its window captures, `strata verify:
/// capturing ...`):
/// the floor the reserve must keep for ours too, measured with the same context and graph pools.
pub(crate) const VANILLA_FREE_FLOOR_MIB: usize = 315;

/// One window group's split: the GPU plan, the kind of every entry (-2 skipped by the route tail skip, -1 CPU, 0 VRAM,
/// 1 PCIe) and the expert of every PCIe group (staging slot order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) struct GroupSplit {
    pub(in crate::qwen_forward) plan: OriginalVerifyGpuPlan,
    pub(in crate::qwen_forward) kinds: Vec<i8>,
    pub(in crate::qwen_forward) pcie_experts: Vec<u32>,
    /// Distinct experts the route tail skip left out (their entries are kind -2).
    pub(in crate::qwen_forward) skipped_experts: usize,
}

/// One adaptive swap: in layer `layer`, expert `incoming` takes the slot of `outgoing`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::qwen_forward) struct Swap {
    pub(in crate::qwen_forward) gain: f32,
    pub(in crate::qwen_forward) layer: usize,
    pub(in crate::qwen_forward) incoming: usize,
    pub(in crate::qwen_forward) outgoing: usize,
}

/// Counters of the tier (the Original's `R4 expert-cache hits` / `adaptive tier` report lines).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResidencyStats {
    pub(crate) groups: u64,
    pub(crate) vram_entries: u64,
    pub(crate) pcie_entries: u64,
    pub(crate) cpu_entries: u64,
    pub(crate) adaptations: u64,
    pub(crate) swaps: u64,
    /// Route tail skip (experimental): entries and distinct experts left out.
    pub(crate) tail_entries: u64,
    pub(crate) tail_experts: u64,
}

/// The registered source spans (gate, up, down) of routed experts by (layer, expert), kept for the life of the stack:
/// the mapped bank never moves, so a span set found once (the per-call scan through the binding costs 30-70 us) is
/// the span set of every later PCIe stage, adaptive swap and lent-slot refill of that expert.
/// `LELEKA_SPAN_CACHE=off` looks every set up again (A/B control).
#[derive(Default)]
pub(crate) struct SpanCache {
    sets: std::collections::HashMap<u32, [ResidentExpertBankSpan; 3]>,
}

/// `LELEKA_PCIE_AUTO=lag` (claude/decode-parity): equalises the two legs of a layer's miss phase. After the CPU pool
/// has
/// computed its share the host looks at flag B (the PCIe copies landed?) and, when they have not, spins until they do:
/// that wait is how much longer the PCIe leg took than the CPU leg (the host would wait for the GPU there anyway, so
/// the
/// measurement costs nothing). Per round the mean lag drives the share in 256ths: a PCIe leg that finishes last lowers
/// it, a PCIe leg that finishes first (no lag at all) raises it a little, probing for the point where they meet. Only
/// the
/// split changes, never what an expert computes.
#[derive(Debug)]
pub(crate) struct PcieLag {
    num: u32,
    lag_us: f64,
    groups: u32,
    ema_us: Option<f64>,
    rounds_since_up: u32,
}

/// `LELEKA_PCIE_AUTO=on` (claude/decode-parity): a hill-climbing controller of the PCIe share. The static share is a
/// balance between the PCIe leg and the CPU pool of a layer, and the best value moves with the staging mode, the link
/// and
/// the hit rate. Rounds are timed from one `apply_pending` to the next; the cost of a round is its time per
/// (misses + 40) entries (the entries the PCIe/CPU legs carry, plus a floor for the fixed work). Levels are shares in
/// 256ths;
/// every `EXPLORE_EVERY` rounds the neighbours of the incumbent are tried for `TRIAL` rounds each and the cheaper one
/// (by
/// EMA) becomes the incumbent. Only the split changes, never what an expert computes.
#[derive(Debug)]
pub(crate) struct PcieAuto {
    levels: Vec<u32>,
    ema: Vec<Option<f64>>,
    incumbent: usize,
    trying: usize,
    left: u32,
    since_explore: u32,
    next_probe_up: bool,
    last: Option<std::time::Instant>,
    misses: u64,
}

/// What survives requests: the routed counts of the adaptive tier (`drive.d.usage`) and the counters.
#[derive(Debug)]
pub(crate) struct ResidencyState {
    /// The bound model's layers, experts and experts per token: the tables below are `layer * experts + expert`.
    pub(crate) shape: RoutedShape,
    usage: Vec<f32>,
    pub(crate) stats: ResidencyStats,
    /// generate.cpp `--dump-routing FILE` (`LELEKA_ORIGINAL_SERVE_DUMP_ROUTING`): every decode window row's routed
    /// experts, as `tools/make_profile.py` reads them (layer i32, k i32, k ids i32, k weights f32).
    routing: Option<std::io::BufWriter<std::fs::File>>,
    /// Cumulative (vram, pcie, cpu) window entries after each verified round of the current request (for the
    /// first-rounds
    /// hit rates; recorded where the adaptive tier is asked for its round).
    marks: Vec<[u64; 3]>,
    /// The counters when the current request began.
    mark_base: [u64; 3],
    pub(crate) spans: SpanCache,
    pub(crate) pcie_auto: Option<PcieAuto>,
    pub(crate) pcie_lag: Option<PcieLag>,
    /// `LELEKA_ORIGINAL_SERVE_PCIE_AUTO`: the link bandwidth when the switch is on, and the controller started from it
    /// at the first round (`start_strata_pcie_auto`).
    strata_pcie_link_gbps: Option<f64>,
    pub(crate) strata_pcie_auto: Option<StrataPcieAuto>,
    pcie_auto_checked: bool,
}

/// The window pool with the VRAM tier: the GPU share of every group published first, the CPU pool on the
/// rest. Lives for one decode phase; borrows the stack's cache, CPU pool and persistent state.
pub(in crate::qwen_forward) struct GpuExpertPool<'p, 'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) moe: &'p MoeWeightCache<'ctx>,
    pub(in crate::qwen_forward) cache: &'p mut OriginalExpertCache<'ctx>,
    pub(in crate::qwen_forward) bank: Rc<MappedExpertBank<'ctx>>,
    pub(in crate::qwen_forward) cpu: &'p mut CpuExpertPool<'a>,
    pub(in crate::qwen_forward) state: &'p mut ResidencyState,
    pub(in crate::qwen_forward) pcie_num: u32,
    pub(in crate::qwen_forward) adapt_every: u32,
    pub(in crate::qwen_forward) adapt_swaps: usize,
    pub(in crate::qwen_forward) adapt_tuning: AdaptTuning,
    /// The route tail skip rank of this decode phase (0 = off; `effective_tail_rank`).
    pub(in crate::qwen_forward) tail_rank: u32,
    /// `layer * experts + expert` -> the expert's pages are page-locked (`MappedExpertBank::locked_experts`); empty =
    /// every expert may
    /// take the PCIe share. Filled only under `LELEKA_PCIE_LOCKED_ONLY` on a pageable bank.
    pub(in crate::qwen_forward) pcie_locked: Vec<bool>,
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tier_env_tests;

mod cpuless_model;
pub(in crate::qwen_forward) use cpuless_model::CacheCover;
mod tail_skip_rank;
pub(crate) use tail_skip_rank::effective_tail_rank;
#[cfg(test)]
pub(crate) use tail_skip_rank::set_tail_skip_arm;
#[cfg(test)]
pub(in crate::qwen_forward) use tail_skip_rank::split_group;
#[cfg(test)]
pub(in crate::qwen_forward) use tail_skip_rank::split_group_tail;
mod adapt_tuning;
mod split_group_pcie;
pub(crate) use adapt_tuning::AdaptTuning;
pub(in crate::qwen_forward) use adapt_tuning::SwapCap;
#[cfg(test)]
use adapt_tuning::adapt_decay;
#[cfg(test)]
use split_group_pcie::choose_swaps_reference;
pub(in crate::qwen_forward) use split_group_pcie::split_group_pcie;
pub(in crate::qwen_forward) use split_group_pcie::{PcieSplitPolicy, RoutedGroup};
pub(in crate::qwen_forward) use split_group_pcie::{choose_swaps, choose_swaps_by};
mod cross_layer_potential;
mod swap_tie_order;
pub(in crate::qwen_forward) use swap_tie_order::TieOrder;
mod strata_pcie_auto;
use strata_pcie_auto::StrataPcieAuto;
mod pcie_auto_on_window_pool;
mod pcie_share_controllers;
mod source_spans;
#[cfg(test)]
mod strata_pcie_auto_tests;
pub(super) use source_spans::source_spans;
mod full_residency;
mod kv_window;
pub(in crate::qwen_forward) use full_residency::Request as PlacementRequest;
pub(in crate::qwen_forward) use kv_window::kv_spec;
pub(in crate::qwen_forward) use kv_window::resident_cells as kv_resident_cells;
mod open_tier;
pub(in crate::qwen_forward) use open_tier::loan_slots;
pub(in crate::qwen_forward) use open_tier::open_tier;
pub(in crate::qwen_forward) use open_tier::refill_lent;
pub(in crate::qwen_forward) use open_tier::settle_refill;
