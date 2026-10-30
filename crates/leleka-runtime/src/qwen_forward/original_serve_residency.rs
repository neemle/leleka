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
//! equal perplexity); a reply with the cache on can differ slightly from one without it. Default off.
use super::{
    contract::{Error, Result},
    moe_weight_cache::MoeWeightCache,
    original_cache_startup::{self, OriginalCacheOptions, OriginalRankedExperts},
    original_serve_pool::{CpuExpertPool, OriginalServePool},
    original_serve_verifier::driver_error,
};
use crate::model_binding::qwen4exp_input::ModelBinding;
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use leleka_cuda_driver::{
    Context, MappedExpertBank, ORIGINAL_VERIFY_MAX_PCIE_FETCHES, OriginalExpertCache, OriginalGpuStream,
    OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyGpuPlan, OriginalVerifyPcieSource,
};
use std::{
    path::PathBuf,
    rc::Rc,
    sync::atomic::{AtomicU32, Ordering},
};

const LAYERS: usize = 48;
const EXPERTS: usize = 512;
const TOP_K: usize = 10;
/// expert_source.cpp `kMaxWindowEntries`.
const MAX_WINDOW_ENTRIES: usize = 128;
/// generate.cpp: a loan keeps at least this many slots for the decode tier.
const LOAN_FLOOR: usize = 128;

/// **EXPERIMENTAL, changes the output** (docs/upstream-port-plan.md row 3.1; upstream `STRATA_ROUTE_TAIL_SKIP`):
/// `LELEKA_ROUTE_TAIL_SKIP=N` (1..=9, unset or 0 = off): a missed expert that every token of the window routes at rank `N` or
/// lower (the rank of the router's descending top-10, 0 = the heaviest) is neither copied over PCIe nor computed on the CPU;
/// its contribution is zero and the other weights are not renormalised. Off while at least `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED`
/// percent (default 90) of the experts are in VRAM. Not a default of any profile until its own quality gate passes.
const TAIL_UNRESOLVED: u32 = u32::MAX;
static TAIL_SKIP_RANK: AtomicU32 = AtomicU32::new(TAIL_UNRESOLVED);
/// The tail-skip rank in force (0 = off): the environment, read once, unless a replay arm set it.
pub(crate) fn tail_skip_rank() -> u32 {
    let rank = TAIL_SKIP_RANK.load(Ordering::Relaxed);
    if rank != TAIL_UNRESOLVED {
        return rank;
    }
    let rank = std::env::var("LELEKA_ROUTE_TAIL_SKIP").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|r| (1..TOP_K as u32).contains(r)).unwrap_or(0);
    TAIL_SKIP_RANK.store(rank, Ordering::Relaxed);
    rank
}
/// Set the rank of an A/B arm of the replay harness (`adaptive@0+tail7`; 0 or out of range = off); `None` goes back to the environment.
pub(crate) fn set_tail_skip_arm(rank: Option<u32>) {
    TAIL_SKIP_RANK.store(rank.map_or(TAIL_UNRESOLVED, |r| if (1..TOP_K as u32).contains(&r) { r } else { 0 }), Ordering::Relaxed);
}
/// The rank this decode phase uses: `tail_skip_rank()` unless the cache holds at least the configured share of all experts.
pub(crate) fn effective_tail_rank(cache: &OriginalExpertCache<'_>) -> u32 {
    let rank = tail_skip_rank();
    if rank == 0 {
        return 0;
    }
    let cached: usize = (0..LAYERS).map(|l| (0..EXPERTS).filter(|&e| cache.resident_slot(l, e).is_some()).count()).sum();
    let percent = 100.0 * cached as f64 / (LAYERS * EXPERTS) as f64;
    let limit = std::env::var("LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(90.0);
    let effective = if percent >= limit { 0 } else { rank };
    static ANNOUNCED: AtomicU32 = AtomicU32::new(TAIL_UNRESOLVED);
    if ANNOUNCED.swap(effective, Ordering::Relaxed) != effective {
        if effective == 0 {
            eprintln!("leleka-serve: route tail skip {rank} is OFF: {percent:.1}% of the experts are in VRAM (limit {limit:.0}%)");
        } else {
            eprintln!("leleka-serve: EXPERIMENTAL route tail skip is ON (LELEKA_ROUTE_TAIL_SKIP={rank}, {percent:.1}% of the experts in VRAM): a missed expert every token of a window routes at rank {rank} or lower is skipped; the OUTPUT CHANGES");
        }
    }
    effective
}

/// generate.cpp `--pcie-mode auto|dma|kernel` (`direct`, the mapped arena, is not ported): how a window stages its
/// PCIe share. `Auto` is DMA on the copy stream (job 981/982, RTX 5090, 6 prompts x 2 passes: +16 % static and +12-15 %
/// adaptive over the copy kernel, which generate.cpp makes its default); `kernel` is the in-graph copy kernel, available
/// wherever the expert source has device aliases (a registered resident bank).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PcieMode {
    Auto,
    Dma,
    Kernel,
}
impl PcieMode {
    /// The `Verifier::set_pcie_mode` value the window graphs are recorded with (0 DMA, 2 copy kernel). `None` when
    /// the copy kernel was asked for and the source cannot feed it.
    pub(crate) fn graph_mode(self, pageable_source: bool, spans_tile: bool) -> Option<u8> {
        let kernel_ok = !pageable_source && spans_tile;
        match self {
            PcieMode::Dma => Some(0),
            PcieMode::Kernel => kernel_ok.then_some(2),
            PcieMode::Auto => Some(0),
        }
    }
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
    /// `--pcie-frac` (0.45 here; generate.cpp's default is 0.55): the share of a group's missed experts staged over PCIe (by the
    /// copy kernel or DMA, `pcie_mode`). Only used while the tier is on.
    pub(crate) pcie_frac: f64,
    /// `pcie_frac` was set by the operator. Unset, a pageable (low-RAM, file-mapped) bank stages nothing over PCIe:
    /// its misses would be DMA'd from pageable pages (job report: 6.7 vs 10-12 tok/s on the 3080 laptop).
    pub(crate) pcie_frac_set: bool,
    /// `--pcie-mode` (auto).
    pub(crate) pcie_mode: PcieMode,
    /// `--adapt-every` (4) and `--adapt-swaps` (96); either 0 turns the adaptive tier off.
    pub(crate) adapt_every: u32,
    pub(crate) adapt_swaps: u32,
    /// `!--no-prefill-borrow` (the loan is taken only with a profile, as in the Original).
    pub(crate) prefill_borrow: bool,
    /// `--resident-budget-gib` over the low-RAM file-mapped bank (0: off): see `pin_resident_complement`.
    pub(crate) resident_budget_gib: f64,
    /// EXPERIMENTAL, port-only (`LELEKA_ORIGINAL_SERVE_SEED`): at the end of each request's prompt phase the experts the
    /// prompt's own prefill routed to replace the least-routed resident ones, in one batch of at most this many swaps
    /// (0: off). Default when the configuration comes from the environment: `DEFAULT_SEED_SWAPS` (on); `ExpertTierConfig::off()` keeps 0. See `original_serve_seed`.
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
    /// EXPERIMENTAL, off by default (0 = no cap; placement-class change, no quality gate yet). `_SEED_MAX_ROWS`: no seed for a prompt whose prefill routed more than this many rows through the experts. The
    /// prompt's top experts cover only 9-10 % of the decode routing at 16k tokens (docs/original-serve.md), and a 100k+ prompt
    /// replaces a good starting set with a worse one.
    pub(crate) seed_max_rows: usize,
}
/// VRAM the per-request verifier (bank, canonical GDN image, window graphs, commit graph) takes at the start of a decode phase,
/// after the expert cache: 1,077 MiB free before it, 563 after (5090, `DBG vram` lines of `runs/speedtrain-ab`).
pub(crate) const VERIFIER_ASSEMBLY_MIB: usize = 514;
/// The lowest free VRAM vanilla Strata 0.2.6 runs with at 256k (315 MiB after its window captures, `strata verify: capturing ...`):
/// the floor the reserve must keep for ours too, measured with the same context and graph pools.
pub(crate) const VANILLA_FREE_FLOOR_MIB: usize = 315;
impl ExpertTierConfig {
    /// Free VRAM the reserves leave at the start of a decode phase, worst case (the cache's quota rounding only adds to it): the
    /// reserves less the verifier assembly. Negative when the verifier cannot fit.
    pub(crate) fn decode_headroom_mib(&self) -> isize {
        (self.reserve_mib + self.decode_reserve_mib) as isize - VERIFIER_ASSEMBLY_MIB as isize
    }
    pub(crate) fn off() -> Self {
        Self {
            slots: 0,
            per_layer: false,
            profile: None,
            reserve_mib: 700,
            // measured (jobs 989/990/988): the per-request verifier needs ~450 MiB, so 1024 left ~550 MiB idle (180k smoke
            // included); 300 gives the auto-sized cache ~+330 slots. 5090, 5 x 245k session (speedtrain-ab): with 300 the card
            // never had less than 563 MiB free (vanilla runs down to 315), so 130 would be safe on the card (E: +87 slots),
            // but the first slots-footprint A/B showed the Context BUDGET is a second ceiling the planner now respects
            // (`usable_room`); 130 stays an opt-in (`LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB=130`) until its own arm measures it.
            decode_reserve_mib: 300,
            // the PCIe share that equalises the legs when the CPU pool and the DMA share the host's memory ceiling
            // (P/(P+C) = 0.45, job 987-b/909; 0.45 vs 0.55: +0.5 % / +4.7 % at the auto-sized cache, equal at 2048 slots)
            pcie_frac: 0.45,
            pcie_frac_set: false,
            pcie_mode: PcieMode::Auto,
            adapt_every: 4,
            adapt_swaps: 96,
            prefill_borrow: true,
            resident_budget_gib: 0.0,
            seed_swaps: 0,
            seed_keep: 0.0,
            seed_usage: 0.0,
            seed_decay: 1.0,
            seed_max_rows: 0,
        }
    }
    /// The tier is on with a slot count or a profile.
    pub(crate) fn enabled(&self) -> bool {
        self.slots != 0 || self.profile.is_some()
    }
    /// generate.cpp: a profile with `--expert-cache 0` takes the auto count.
    pub(crate) fn effective_slots(&self) -> i32 {
        if self.slots == 0 && self.profile.is_some() { -1 } else { self.slots }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if self.slots < -1 || !self.pcie_frac.is_finite() || !(0.0..=1.0).contains(&self.pcie_frac) || self.adapt_swaps > 4096
            || !self.resident_budget_gib.is_finite() || self.resident_budget_gib < 0.0
            || !self.seed_keep.is_finite() || self.seed_keep < 0.0 || !self.seed_usage.is_finite() || self.seed_usage < 0.0
            || !(0.0..=1.0).contains(&self.seed_decay) || self.seed_swaps > LAYERS * EXPERTS
        {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    /// `pcie_num = clamp(round(pcie_frac * 256), 0, 256)`.
    pub(crate) fn pcie_num(&self) -> u32 {
        (self.pcie_frac * 256.0 + 0.5).clamp(0.0, 256.0) as u32
    }
    /// `pcie_num` for the bank the tier reads: the default 0.55 needs a registered (pinned, aliased) source; a
    /// pageable mapped bank takes 0 unless the operator set a share.
    pub(crate) fn pcie_num_for(&self, pageable_source: bool) -> u32 {
        if pageable_source && !self.pcie_frac_set { 0 } else { self.pcie_num() }
    }
    pub(crate) fn adaptive(&self) -> bool {
        self.adapt_every > 0 && self.adapt_swaps > 0
    }
    /// The serve stack's environment switches (also the smoke's): `LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS`
    /// (`auto` | N), `_EXPERT_PROFILE` (path), `_EXPERT_PER_LAYER` (`yes`), `_VRAM_RESERVE_MIB`,
    /// `_DECODE_RESERVE_MIB`, `_PCIE_FRAC`, `_ADAPT_EVERY`, `_ADAPT_SWAPS`, `_PREFILL_BORROW` (`no`).
    /// A value that does not parse is refused, never ignored.
    pub(crate) fn from_environment() -> Result<Self> {
        let var = |name: &str| std::env::var(format!("LELEKA_ORIGINAL_SERVE_{name}")).ok();
        let mut config = Self::off();
        if let Some(v) = var("EXPERT_SLOTS") {
            config.slots = if v == "auto" { -1 } else { v.parse().map_err(|_| Error::InvalidDimension)? };
        }
        config.profile = std::env::var_os("LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE").map(PathBuf::from);
        if let Some(v) = var("EXPERT_PER_LAYER") {
            config.per_layer = matches!(v.as_str(), "yes" | "1" | "on");
        }
        let number = |name: &str, into: &mut usize| -> Result<()> {
            if let Some(v) = var(name) {
                *into = v.parse().map_err(|_| Error::InvalidDimension)?;
            }
            Ok(())
        };
        number("VRAM_RESERVE_MIB", &mut config.reserve_mib)?;
        number("DECODE_RESERVE_MIB", &mut config.decode_reserve_mib)?;
        if let Some(v) = var("PCIE_FRAC") {
            config.pcie_frac = v.parse().map_err(|_| Error::InvalidDimension)?;
            config.pcie_frac_set = true;
        }
        if let Some(v) = var("PCIE_MODE") {
            config.pcie_mode = match v.as_str() {
                "auto" => PcieMode::Auto,
                "dma" => PcieMode::Dma,
                "kernel" => PcieMode::Kernel,
                _ => return Err(Error::InvalidDimension),
            };
        }
        if let Some(v) = var("ADAPT_EVERY") {
            config.adapt_every = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = var("ADAPT_SWAPS") {
            config.adapt_swaps = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = var("PREFILL_BORROW") {
            config.prefill_borrow = !matches!(v.as_str(), "no" | "0" | "off");
        }
        if let Some(v) = var("RESIDENT_BUDGET_GIB") {
            config.resident_budget_gib = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        // Default ON (operator decision: long-running agent sessions; a fresh process starts from the prompt's own
        // routing). `LELEKA_ORIGINAL_SERVE_SEED=off` restores the plain profile start.
        config.seed_swaps = super::original_serve_seed::DEFAULT_SEED_SWAPS;
        if let Some(v) = var("SEED") {
            config.seed_swaps = match v.as_str() {
                "off" | "no" | "0" => 0,
                "on" | "yes" => super::original_serve_seed::DEFAULT_SEED_SWAPS,
                n => n.parse().map_err(|_| Error::InvalidDimension)?,
            };
        }
        if let Some(v) = var("SEED_KEEP") {
            config.seed_keep = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = var("SEED_USAGE") {
            config.seed_usage = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = var("SEED_DECAY") {
            config.seed_decay = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = var("SEED_MAX_ROWS") {
            config.seed_max_rows = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        config.validate()?;
        Ok(config)
    }
}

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

/// expert_source.cpp `expert_pool_dispatch_multi`, the GPU share: `ids` are the group's `rows * k` routed
/// ids, `resident(e)` the VRAM slot of expert `e` of this layer, `pcie_num` the PCIe share in 256ths (0: no
/// PCIe), `staging` the group's staging blobs. `cap` is the window's plan capacity (`max_t * k`).
#[cfg(test)]
pub(in crate::qwen_forward) fn split_group(
    ids: &[i32],
    k: usize,
    cap: usize,
    resident: impl Fn(u32) -> Option<usize>,
    pcie_num: u32,
    staging: usize,
) -> Result<GroupSplit> {
    split_group_tail(ids, k, cap, resident, pcie_num, staging, 0)
}

/// `split_group` with the route tail skip: `tail_rank > 0` (1..k) leaves out every missed expert whose best rank over the
/// entries that route it is at least `tail_rank` (expert_source.cpp `STRATA_ROUTE_TAIL_SKIP`); its entries are kind -2: not
/// in the plan, not staged, not computed. They are taken out of the miss count before the PCIe share is rounded.
pub(in crate::qwen_forward) fn split_group_tail(
    ids: &[i32],
    k: usize,
    cap: usize,
    resident: impl Fn(u32) -> Option<usize>,
    pcie_num: u32,
    staging: usize,
    tail_rank: u32,
) -> Result<GroupSplit> {
    split_group_pcie(ids, k, cap, resident, pcie_num, staging, tail_rank, |_| true)
}

/// `split_group_tail` with a say in which misses may take the PCIe share: only an expert `pcie_ok` accepts is staged, the share
/// is still `nmiss * pcie_num >> 8` of ALL the misses but capped by the number that are eligible, and it is the last eligible
/// misses in routing order. `|_| true` is the unrestricted split. The pageable file-mapped bank uses it to keep PCIe to experts
/// whose pages are page-locked (`LELEKA_PCIE_LOCKED_ONLY`): a copy out of pageable pages is staged by the driver on the calling
/// thread, which is the thread that drives the whole window.
#[allow(clippy::too_many_arguments)]
pub(in crate::qwen_forward) fn split_group_pcie(
    ids: &[i32],
    k: usize,
    cap: usize,
    resident: impl Fn(u32) -> Option<usize>,
    pcie_num: u32,
    staging: usize,
    tail_rank: u32,
    pcie_ok: impl Fn(u32) -> bool,
) -> Result<GroupSplit> {
    let n = ids.len();
    if k == 0 || n == 0 || n % k != 0 || n > MAX_WINDOW_ENTRIES || n > cap || pcie_num > 256 {
        return Err(Error::InvalidDimension);
    }
    let valid = |e: i32| (0..EXPERTS as i32).contains(&e);
    // first_of[i]: the first entry with the same id; distinct: the first entries in routing order
    let mut first_of = vec![0usize; n];
    let mut distinct = Vec::with_capacity(n);
    let mut nmiss = 0usize;
    for i in 0..n {
        first_of[i] = (0..i).find(|&j| ids[j] == ids[i]).map_or(i, |j| first_of[j]);
        if first_of[i] == i {
            distinct.push(i);
            if valid(ids[i]) && resident(ids[i] as u32).is_none() {
                nmiss += 1;
            }
        }
    }
    // the route tail skip: a missed expert no token of the window routes above rank `tail_rank` is dropped
    let mut skip = vec![false; n];
    let mut skipped_experts = 0usize;
    if tail_rank > 0 {
        let mut best = vec![usize::MAX; n];
        for i in 0..n {
            best[first_of[i]] = best[first_of[i]].min(i % k);
        }
        for &i0 in &distinct {
            if valid(ids[i0]) && resident(ids[i0] as u32).is_none() && best[i0] >= tail_rank as usize {
                skip[i0] = true;
                skipped_experts += 1;
                nmiss -= 1;
            }
        }
    }
    let mut m = if pcie_num > 0 { (nmiss * pcie_num as usize) >> 8 } else { 0 };
    // the misses that may be staged (all of them unless the caller restricts the share)
    let eligible = distinct.iter().filter(|&&i0| !skip[i0] && valid(ids[i0]) && resident(ids[i0] as u32).is_none() && pcie_ok(ids[i0] as u32)).count();
    m = m.min(eligible);
    let mut eligible_rank = 0usize;
    let mut kinds = vec![-1i8; n];
    let mut plan = OriginalVerifyGpuPlan::new();
    let mut pcie_groups: Vec<Vec<u16>> = Vec::new();
    let mut pcie_experts = Vec::new();
    for &i0 in &distinct {
        let e = ids[i0];
        let mut kind = -1i8;
        let mut slot = None;
        if skip[i0] {
            kind = -2;
        } else if valid(e) {
            match resident(e as u32) {
                Some(s) => {
                    kind = 0;
                    slot = Some(s);
                }
                None => {
                    if pcie_ok(e as u32) {
                        if eligible_rank >= eligible - m && pcie_groups.len() < staging && pcie_groups.len() < ORIGINAL_VERIFY_MAX_PCIE_FETCHES {
                            kind = 1;
                        }
                        eligible_rank += 1;
                    }
                }
            }
        }
        let members: Vec<u16> = (i0..n).filter(|&i| first_of[i] == i0).map(|i| i as u16).collect();
        for &i in &members {
            kinds[usize::from(i)] = kind;
        }
        match (kind, slot) {
            (0, Some(s)) => plan.push_vram(s, members),
            (1, _) => {
                pcie_groups.push(members);
                pcie_experts.push(e as u32);
            }
            _ => {}
        }
    }
    for members in pcie_groups {
        plan.push_pcie(members);
    }
    Ok(GroupSplit { plan, kinds, pcie_experts, skipped_experts })
}

/// One adaptive swap: in layer `layer`, expert `incoming` takes the slot of `outgoing`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::qwen_forward) struct Swap {
    pub(in crate::qwen_forward) gain: f32,
    pub(in crate::qwen_forward) layer: usize,
    pub(in crate::qwen_forward) incoming: usize,
    pub(in crate::qwen_forward) outgoing: usize,
}

/// `LELEKA_PCIE_LOCKED_ONLY=on|1` (read once): over a pageable file-mapped bank only the experts whose pages `pin_resident` locked may
/// take the PCIe share; every other miss stays with the CPU pool. Off by default (the unrestricted split).
pub(in crate::qwen_forward) fn pcie_locked_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_PCIE_LOCKED_ONLY").is_ok_and(|v| v == "on" || v == "1"))
}

/// Experiment knobs of the adaptive tier (claude/decode-parity; the defaults are generate.cpp's constants):
/// `LELEKA_ADAPT_MIN_COUNT` (2.0: the least routed count a missing expert needs to be swapped in),
/// `LELEKA_ADAPT_MARGIN` (1.5: the count lead over the victim), `LELEKA_ADAPT_DECAY` (0.7: counts decay per adaptation).
fn adapt_tuning() -> (f32, f32, f32) {
    static TUNING: std::sync::OnceLock<(f32, f32, f32)> = std::sync::OnceLock::new();
    *TUNING.get_or_init(|| {
        let var = |name: &str, default: f32| std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(default);
        let decay = adapt_decay(std::env::var("LELEKA_ADAPT_DECAY").ok().as_deref());
        if let Some(line) = decay.1 {
            eprintln!("leleka-serve {line}");
        }
        (var("LELEKA_ADAPT_MIN_COUNT", 2.0), var("LELEKA_ADAPT_MARGIN", 1.5), decay.0)
    })
}

/// Default of `LELEKA_ADAPT_DECAY` (generate.cpp's constant).
const ADAPT_DECAY_DEFAULT: f32 = 0.7;

/// `LELEKA_ADAPT_DECAY` must lie in 0..=1 (upstream 4a7e373d): above 1 the usage counts grow without end (inf after a few hundred
/// adaptations) and the swap gains turn NaN, which breaks the swap sort; below 0 the counts flip sign. Anything else (out of range,
/// not a finite number) falls back to the default, with the line to log. Unset gives the default silently.
fn adapt_decay(raw: Option<&str>) -> (f32, Option<String>) {
    let Some(text) = raw else { return (ADAPT_DECAY_DEFAULT, None) };
    match text.trim().parse::<f32>() {
        Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, None),
        _ => (
            ADAPT_DECAY_DEFAULT,
            Some(format!("LELEKA_ADAPT_DECAY={text:?} is outside 0..1; using {ADAPT_DECAY_DEFAULT}")),
        ),
    }
}

/// generate.cpp `adapt`'s ranking over `usage[l * 512 + e]`: per layer the non-resident experts routed at
/// least twice (most first) against the resident ones (least first), pairwise while
/// `cand >= vict + 1.5`; all layers' swaps by gain, the best `max_swaps`. Ties keep ascending expert / layer
/// order (`std::sort` leaves tie order unspecified).
pub(in crate::qwen_forward) fn choose_swaps(usage: &[f32], resident: impl Fn(usize, usize) -> bool, max_swaps: usize) -> Vec<Swap> {
    let (min_count, margin, _) = adapt_tuning();
    let mut swaps = Vec::new();
    if usage.len() != LAYERS * EXPERTS {
        return swaps;
    }
    let mut cand: Vec<(f32, usize)> = Vec::with_capacity(EXPERTS);
    let mut vict: Vec<(f32, usize)> = Vec::with_capacity(EXPERTS);
    for layer in 0..LAYERS {
        let u = &usage[layer * EXPERTS..(layer + 1) * EXPERTS];
        cand.clear();
        vict.clear();
        for (e, &value) in u.iter().enumerate() {
            if !resident(layer, e) {
                if value >= min_count {
                    cand.push((value, e));
                }
            } else {
                vict.push((value, e));
            }
        }
        if cand.is_empty() || vict.is_empty() {
            continue;
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Only as many victims as there are candidates can pair. The stable sort by value of experts pushed in ascending order is the order
        // by (value, expert): selecting the `m` least of that total order and sorting only those gives the same first `m` without sorting all residents.
        let m = cand.len().min(vict.len());
        let by_value_then_expert = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if m < vict.len() {
            vict.select_nth_unstable_by(m - 1, by_value_then_expert);
            vict.truncate(m);
        }
        vict.sort_by(by_value_then_expert);
        for (c, v) in cand.iter().zip(&vict) {
            if c.0 < v.0 + margin {
                break;
            }
            swaps.push(Swap { gain: c.0 - v.0, layer, incoming: c.1, outgoing: v.1 });
        }
    }
    swaps.sort_by(|a, b| b.gain.total_cmp(&a.gain));
    swaps.truncate(max_swaps);
    swaps
}

/// The earlier implementation (full sorts), kept to prove the faster one picks exactly the same swaps in the same order.
#[cfg(test)]
fn choose_swaps_reference(usage: &[f32], resident: impl Fn(usize, usize) -> bool, max_swaps: usize) -> Vec<Swap> {
    let (min_count, margin, _) = adapt_tuning();
    let mut swaps = Vec::new();
    if usage.len() != LAYERS * EXPERTS {
        return swaps;
    }
    for layer in 0..LAYERS {
        let u = &usage[layer * EXPERTS..(layer + 1) * EXPERTS];
        let mut cand: Vec<(f32, usize)> = Vec::new();
        let mut vict: Vec<(f32, usize)> = Vec::new();
        for (e, &value) in u.iter().enumerate() {
            if !resident(layer, e) {
                if value >= min_count {
                    cand.push((value, e));
                }
            } else {
                vict.push((value, e));
            }
        }
        if cand.is_empty() || vict.is_empty() {
            continue;
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        vict.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (c, v) in cand.iter().zip(&vict) {
            if c.0 < v.0 + margin {
                break;
            }
            swaps.push(Swap { gain: c.0 - v.0, layer, incoming: c.1, outgoing: v.1 });
        }
    }
    swaps.sort_by(|a, b| b.gain.total_cmp(&a.gain));
    swaps.truncate(max_swaps);
    swaps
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
impl ResidencyStats {
    pub(crate) fn describe(&self) -> String {
        let all = (self.vram_entries + self.pcie_entries + self.cpu_entries).max(1) as f64;
        let tail = if self.tail_entries > 0 { format!(", route tail skip {} entries / {} experts", self.tail_entries, self.tail_experts) } else { String::new() };
        format!(
            "expert tier: {} layer groups, entries vram {} ({:.1}%) pcie {} ({:.1}%) cpu {} ({:.1}%), {} adaptations, {} swaps{}",
            self.groups,
            self.vram_entries,
            100.0 * self.vram_entries as f64 / all,
            self.pcie_entries,
            100.0 * self.pcie_entries as f64 / all,
            self.cpu_entries,
            100.0 * self.cpu_entries as f64 / all,
            self.adaptations,
            self.swaps,
            tail
        )
    }
}

/// The registered source spans (gate, up, down) of routed experts by (layer, expert), kept for the life of the stack:
/// the mapped bank never moves, so a span set found once (the per-call scan through the binding costs 30-70 us) is
/// the span set of every later PCIe stage, adaptive swap and lent-slot refill of that expert.
/// `LELEKA_SPAN_CACHE=off` looks every set up again (A/B control).
#[derive(Default)]
pub(crate) struct SpanCache {
    sets: std::collections::HashMap<u32, [ResidentExpertBankSpan; 3]>,
}
impl std::fmt::Debug for SpanCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpanCache({} sets)", self.sets.len())
    }
}
fn span_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LELEKA_SPAN_CACHE").is_ok_and(|v| v == "off" || v == "0"))
}
impl SpanCache {
    fn key(layer: usize, expert: u32) -> u32 {
        (layer * EXPERTS) as u32 + expert
    }
    fn get(&self, layer: usize, expert: u32) -> Option<[ResidentExpertBankSpan; 3]> {
        self.sets.get(&Self::key(layer, expert)).cloned()
    }
    fn contains(&self, layer: usize, expert: u32) -> bool {
        self.sets.contains_key(&Self::key(layer, expert))
    }
    fn insert(&mut self, layer: usize, expert: u32, spans: [ResidentExpertBankSpan; 3]) {
        self.sets.insert(Self::key(layer, expert), spans);
    }
}

/// `LELEKA_PCIE_AUTO=lag` (claude/decode-parity): equalises the two legs of a layer's miss phase. After the CPU pool has
/// computed its share the host looks at flag B (the PCIe copies landed?) and, when they have not, spins until they do:
/// that wait is how much longer the PCIe leg took than the CPU leg (the host would wait for the GPU there anyway, so the
/// measurement costs nothing). Per round the mean lag drives the share in 256ths: a PCIe leg that finishes last lowers
/// it, a PCIe leg that finishes first (no lag at all) raises it a little, probing for the point where they meet. Only the
/// split changes, never what an expert computes.
#[derive(Debug)]
pub(crate) struct PcieLag {
    num: u32,
    lag_us: f64,
    groups: u32,
    ema_us: Option<f64>,
    rounds_since_up: u32,
}
impl PcieLag {
    const MIN: u32 = 32;
    const MAX: u32 = 176;
    const WAIT: std::time::Duration = std::time::Duration::from_millis(3);
    pub(crate) fn from_environment(start_num: u32) -> Option<Self> {
        if !std::env::var("LELEKA_PCIE_AUTO").is_ok_and(|v| v == "lag") || start_num == 0 {
            return None;
        }
        Some(Self { num: start_num.clamp(Self::MIN, Self::MAX), lag_us: 0.0, groups: 0, ema_us: None, rounds_since_up: 0 })
    }
    pub(crate) fn pcie_num(&self) -> u32 {
        self.num
    }
    /// One group with PCIe experts: how long after the CPU leg the copies landed (spins until then, bounded).
    pub(crate) fn measure(&mut self, landed: impl Fn() -> bool) {
        let started = std::time::Instant::now();
        while !landed() {
            if started.elapsed() > Self::WAIT {
                break;
            }
            std::hint::spin_loop();
        }
        self.lag_us += started.elapsed().as_secs_f64() * 1e6;
        self.groups += 1;
    }
    /// Round boundary: move the share by the round's mean lag per measured group.
    pub(crate) fn round(&mut self) {
        let (lag, groups) = (std::mem::take(&mut self.lag_us), std::mem::take(&mut self.groups));
        if groups < 8 {
            return;
        }
        let mean = lag / f64::from(groups);
        let ema = self.ema_us.map_or(mean, |old| 0.6 * old + 0.4 * mean);
        self.ema_us = Some(ema);
        self.rounds_since_up += 1;
        if ema > 25.0 {
            self.num = self.num.saturating_sub(if ema > 120.0 { 10 } else { 5 }).max(Self::MIN);
            self.rounds_since_up = 0;
        } else if ema < 4.0 && self.rounds_since_up >= 3 {
            self.num = (self.num + 3).min(Self::MAX);
            self.rounds_since_up = 0;
        }
    }
}

/// `LELEKA_PCIE_AUTO=on` (claude/decode-parity): a hill-climbing controller of the PCIe share. The static share is a
/// balance between the PCIe leg and the CPU pool of a layer, and the best value moves with the staging mode, the link and
/// the hit rate. Rounds are timed from one `apply_pending` to the next; the cost of a round is its time per
/// (misses + 40) entries (the entries the PCIe/CPU legs carry, plus a floor for the fixed work). Levels are shares in 256ths;
/// every `EXPLORE_EVERY` rounds the neighbours of the incumbent are tried for `TRIAL` rounds each and the cheaper one (by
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
impl PcieAuto {
    const TRIAL: u32 = 6;
    const EXPLORE_EVERY: u32 = 30;
    pub(crate) fn from_environment(start_num: u32) -> Option<Self> {
        if !std::env::var("LELEKA_PCIE_AUTO").is_ok_and(|v| v == "on") || start_num == 0 {
            return None;
        }
        let levels: Vec<u32> = (2..=10).map(|i| i * 16).collect(); // 0.125 .. 0.625
        let incumbent = levels.iter().enumerate().min_by_key(|(_, l)| l.abs_diff(start_num)).map_or(0, |(i, _)| i);
        Some(Self {
            ema: vec![None; levels.len()],
            levels,
            incumbent,
            trying: incumbent,
            left: Self::TRIAL,
            since_explore: 0,
            next_probe_up: false,
            last: None,
            misses: 0,
        })
    }
    pub(crate) fn pcie_num(&self) -> u32 {
        self.levels[self.trying]
    }
    pub(crate) fn add_misses(&mut self, n: usize) {
        self.misses += n as u64;
    }
    /// Round boundary: score the round that just ended under `trying`, then pick the level of the next one.
    pub(crate) fn round(&mut self) {
        let now = std::time::Instant::now();
        let ended = self.last.replace(now);
        let misses = std::mem::take(&mut self.misses);
        let Some(then) = ended else { return };
        if misses == 0 {
            return;
        }
        let cost = now.duration_since(then).as_secs_f64() * 1e3 / (misses as f64 + 40.0 * 48.0);
        let slot = &mut self.ema[self.trying];
        *slot = Some(slot.map_or(cost, |old| 0.7 * old + 0.3 * cost));
        self.left = self.left.saturating_sub(1);
        self.since_explore += 1;
        if self.trying != self.incumbent {
            if self.left == 0 {
                // the trial ended: keep the cheaper of the two
                let (a, b) = (self.ema[self.trying].unwrap_or(f64::MAX), self.ema[self.incumbent].unwrap_or(f64::MAX));
                if a < b {
                    self.incumbent = self.trying;
                }
                self.trying = self.incumbent;
                self.left = 0;
            }
        } else if self.since_explore >= Self::EXPLORE_EVERY {
            self.since_explore = 0;
            let target = if self.next_probe_up { self.incumbent + 1 } else { self.incumbent.wrapping_sub(1) };
            self.next_probe_up = !self.next_probe_up;
            if target < self.levels.len() {
                self.ema[target] = None;
                self.trying = target;
                self.left = Self::TRIAL;
            }
        }
    }
}

/// What survives requests: the routed counts of the adaptive tier (`drive.d.usage`) and the counters.
#[derive(Debug, Default)]
pub(crate) struct ResidencyState {
    usage: Vec<f32>,
    pub(crate) stats: ResidencyStats,
    /// generate.cpp `--dump-routing FILE` (`LELEKA_ORIGINAL_SERVE_DUMP_ROUTING`): every decode window row's routed
    /// experts, as `tools/make_profile.py` reads them (layer i32, k i32, k ids i32, k weights f32).
    routing: Option<std::io::BufWriter<std::fs::File>>,
    /// Cumulative (vram, pcie, cpu) window entries after each verified round of the current request (for the first-rounds
    /// hit rates; recorded where the adaptive tier is asked for its round).
    marks: Vec<[u64; 3]>,
    /// The counters when the current request began.
    mark_base: [u64; 3],
    pub(crate) spans: SpanCache,
    pub(crate) pcie_auto: Option<PcieAuto>,
    pub(crate) pcie_lag: Option<PcieLag>,
    pcie_auto_checked: bool,
}
impl ResidencyState {
    pub(crate) fn new(config: &ExpertTierConfig) -> Self {
        let routing = std::env::var_os("LELEKA_ORIGINAL_SERVE_DUMP_ROUTING")
            .and_then(|path| std::fs::File::create(path).ok())
            .map(std::io::BufWriter::new);
        Self {
            usage: if config.adaptive() { vec![0.0; LAYERS * EXPERTS] } else { Vec::new() },
            stats: ResidencyStats::default(),
            routing,
            pcie_auto: None,
            pcie_lag: None,
            pcie_auto_checked: false,
            marks: Vec::new(),
            mark_base: [0; 3],
            spans: SpanCache::default(),
        }
    }
    /// A new request: the per-round marks start over (the counters and the adaptive counts survive).
    pub(crate) fn begin_request(&mut self) {
        self.marks.clear();
        self.mark_base = [self.stats.vram_entries, self.stats.pcie_entries, self.stats.cpu_entries];
    }
    /// Cumulative (vram, pcie, cpu) entries after each round of the last request, from the request's own start.
    pub(crate) fn round_marks(&self) -> Vec<[u64; 3]> {
        self.marks.iter().map(|m| [m[0] - self.mark_base[0], m[1] - self.mark_base[1], m[2] - self.mark_base[2]]).collect()
    }
    /// The adaptive tier's routed counts (`layer * 512 + expert`; empty when the tier is off).
    pub(crate) fn usage(&self) -> &[f32] {
        &self.usage
    }
    /// A fresh adaptive history: the routed counts start empty (the experiments' first-request state).
    pub(crate) fn clear_usage(&mut self) {
        self.usage.iter_mut().for_each(|v| *v = 0.0);
    }
    /// Add `scale * counts` (`layer * 512 + expert`) to the adaptive tier's routed counts (no-op when it is off).
    pub(crate) fn add_usage(&mut self, counts: &[f32], scale: f32) {
        if self.usage.len() == counts.len() && scale > 0.0 {
            for (u, &c) in self.usage.iter_mut().zip(counts) {
                *u += scale * c;
            }
        }
    }
    /// Write the buffered routing records out (end of a request).
    pub(crate) fn flush_routing(&mut self) {
        if let Some(routing) = self.routing.as_mut() {
            let _ = std::io::Write::flush(routing);
        }
    }
    fn record_routing(&mut self, layer: usize, ids: &[i32], weights: &[f32]) {
        let Some(routing) = self.routing.as_mut() else { return };
        if ids.len() != weights.len() {
            return;
        }
        let mut record = Vec::with_capacity(8 + 8 * TOP_K);
        for (row, w) in ids.chunks_exact(TOP_K).zip(weights.chunks_exact(TOP_K)) {
            record.clear();
            record.extend_from_slice(&(layer as i32).to_le_bytes());
            record.extend_from_slice(&(TOP_K as i32).to_le_bytes());
            row.iter().for_each(|e| record.extend_from_slice(&e.to_le_bytes()));
            w.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes()));
            let _ = std::io::Write::write_all(routing, &record);
        }
    }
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
    /// The route tail skip rank of this decode phase (0 = off; `effective_tail_rank`).
    pub(in crate::qwen_forward) tail_rank: u32,
    /// `layer * 512 + expert` -> the expert's pages are page-locked (`MappedExpertBank::locked_experts`); empty = every expert may
    /// take the PCIe share. Filled only under `LELEKA_PCIE_LOCKED_ONLY` on a pageable bank.
    pub(in crate::qwen_forward) pcie_locked: Vec<bool>,
}
impl GpuExpertPool<'_, '_, '_> {
    fn source_spans(&mut self, layer: usize, experts: &[u32]) -> Result<Vec<[ResidentExpertBankSpan; 3]>> {
        source_spans(&mut *self.cpu, &self.bank, self.moe, self.binding, &mut self.state.spans, layer, experts)
    }
}
/// The source spans of `experts` of `layer`, in order: from the cache when seen before, else through the CPU
/// tier's admission (or the binding's own scan on the legacy path) and remembered.
pub(super) fn source_spans(
    cpu: &mut CpuExpertPool<'_>,
    bank: &MappedExpertBank<'_>,
    moe: &MoeWeightCache<'_>,
    binding: &ModelBinding,
    known: &mut SpanCache,
    layer: usize,
    experts: &[u32],
) -> Result<Vec<[ResidentExpertBankSpan; 3]>> {
    {
        let cached = span_cache_enabled();
        let fetch: Vec<u32> = if cached {
            experts.iter().copied().filter(|&e| !known.contains(layer, e)).collect()
        } else {
            experts.to_vec()
        };
        let mut fetched: Vec<[ResidentExpertBankSpan; 3]> = Vec::new();
        fetched.try_reserve_exact(fetch.len()).map_err(|_| Error::InputAllocation)?;
        if !fetch.is_empty() {
            // The direct CPU tier's admission (one fence per group, rows scanned once per expert) serves the
            // PCIe sources too; the legacy path keeps the per-expert full scan.
            match cpu.admitted_spans(layer as u32, &fetch) {
                Some(admitted) => {
                    for spans_of in admitted? {
                        if !bank.eligible(&spans_of) {
                            return Err(Error::IdentityMismatch);
                        }
                        fetched.push(spans_of);
                    }
                }
                None => {
                    for &e in &fetch {
                        fetched.push(moe.original_expert_spans(binding, layer as u32, e)?);
                    }
                }
            }
        }
        if !cached {
            return Ok(fetched);
        }
        for (&e, spans_of) in fetch.iter().zip(fetched) {
            known.insert(layer, e, spans_of);
        }
        let mut spans = Vec::new();
        spans.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
        for &e in experts {
            spans.push(known.get(layer, e).ok_or(Error::IdentityMismatch)?);
        }
        Ok(spans)
    }
}
impl<'ctx> OriginalServePool<'ctx> for GpuExpertPool<'_, '_, 'ctx> {
    fn run_group(
        &mut self,
        rows: OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, 'ctx>,
        copy: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let layer = rows.layer;
        if layer >= LAYERS || rows.ids.is_empty() || rows.ids.len() % TOP_K != 0 {
            return Err(Error::InvalidDimension);
        }
        let mut clock = super::original_serve_pool::window_trace::now();
        self.state.record_routing(layer, rows.ids, rows.route_weights);
        if !self.state.usage.is_empty() {
            for &e in rows.ids {
                if (0..EXPERTS as i32).contains(&e) {
                    self.state.usage[layer * EXPERTS + e as usize] += 1.0;
                }
            }
        }
        let profile_split = super::original_serve_profile::span("pool.split");
        let cache = &*self.cache;
        let locked = &self.pcie_locked;
        let split = split_group_pcie(
            rows.ids,
            TOP_K,
            sink.plan_capacity(),
            |e| cache.resident_slot(layer, e as usize),
            self.state.pcie_lag.as_ref().map(PcieLag::pcie_num).or_else(|| self.state.pcie_auto.as_ref().map(PcieAuto::pcie_num)).unwrap_or(self.pcie_num),
            sink.staging_capacity(),
            self.tail_rank,
            |e| locked.is_empty() || locked.get(layer * EXPERTS + e as usize).copied().unwrap_or(false),
        )?;
        if let Some(auto) = self.state.pcie_auto.as_mut() {
            auto.add_misses(split.kinds.iter().filter(|&&k| k == -1 || k == 1).count());
        }
        super::original_serve_pool::window_trace::lap(super::original_serve_pool::window_trace::GPU_SPLIT, &mut clock);
        drop(profile_split);
        let profile_spans = super::original_serve_profile::span("pool.spans");
        let spans = source_spans(&mut *self.cpu, &self.bank, self.moe, self.binding, &mut self.state.spans, layer, &split.pcie_experts)?;
        super::original_serve_pool::window_trace::lap(super::original_serve_pool::window_trace::PCIE_SPANS, &mut clock);
        super::original_serve_pool::window_trace::add(super::original_serve_pool::window_trace::PCIE_EXPERTS, split.pcie_experts.len() as f64);
        drop(profile_spans);
        let profile_publish = super::original_serve_profile::span("pool.publish_plan");
        let pcie = (self.pcie_num > 0).then_some(OriginalVerifyPcieSource { bank: &self.bank, spans: &spans });
        sink.publish_gpu_plan(&split.plan, cache, pcie, copy).map_err(|e| driver_error(&e))?;
        drop(profile_publish);
        // only the CPU's own entries are computed; the GPU's and the skipped ones are written as zeros (the window's copy kernel
        // takes a skipped entry from the mapped sink, so its zero row is its contribution)
        let include: Vec<bool> = split.kinds.iter().map(|&k| k == -1).collect();
        let stats = &mut self.state.stats;
        stats.groups += 1;
        stats.tail_experts += split.skipped_experts as u64;
        for &kind in &split.kinds {
            match kind {
                0 => stats.vram_entries += 1,
                1 => stats.pcie_entries += 1,
                -2 => stats.tail_entries += 1,
                _ => stats.cpu_entries += 1,
            }
        }
        if self.cpu.lookahead_running() && layer + 1 < LAYERS {
            let next = layer + 1;
            self.cpu.set_next_resident(|e| cache.resident_slot(next, e).is_some());
        }
        super::original_serve_pool::window_trace::lap(super::original_serve_pool::window_trace::GPU_SPLIT, &mut clock);
        let _p = super::original_serve_profile::span("pool.cpu");
        let ran = self.cpu.run_entries(rows, sink, Some(&include));
        if ran.is_ok() && !split.pcie_experts.is_empty() {
            if let Some(lag) = self.state.pcie_lag.as_mut() {
                lag.measure(|| sink.copies_landed().unwrap_or(true));
            }
        }
        ran
    }
    fn apply_pending(&mut self) -> Result<()> {
        if !self.state.pcie_auto_checked {
            self.state.pcie_auto_checked = true;
            self.state.pcie_auto = PcieAuto::from_environment(self.pcie_num);
            self.state.pcie_lag = PcieLag::from_environment(self.pcie_num);
        }
        if let Some(auto) = self.state.pcie_auto.as_mut() {
            auto.round();
        }
        if let Some(lag) = self.state.pcie_lag.as_mut() {
            lag.round();
        }
        // The swaps issued beside the previous commit land before this window (`apply_pending(true)`): their copies
        // would otherwise read host memory while the CPU pool streams its experts (job 803: the overlap costs the CPU
        // share more than the wait), and the resident set no longer depends on when the copies finished.
        // LELEKA_SERVE_SWAP_WAIT=off polls instead (generate.cpp `apply_pending(false)`).
        if swap_wait() {
            return self.cache.wait_swaps().map_err(|e| driver_error(&e));
        }
        self.cache.poll_swaps().map(|_| ()).map_err(|e| driver_error(&e))
    }
    fn begin_adaptation(&mut self, next_round: u64) -> Result<()> {
        let stats = self.state.stats;
        self.state.marks.push([stats.vram_entries, stats.pcie_entries, stats.cpu_entries]);
        if self.state.usage.is_empty() || self.adapt_every == 0 || next_round % u64::from(self.adapt_every) != 0 {
            return Ok(());
        }
        // `if (!pending.empty()) return true;`: the previous swaps are still in flight (no decay either)
        if self.cache.swaps_pending() {
            return Ok(());
        }
        let cache = &*self.cache;
        let p = super::original_serve_profile::span("adapt.choose");
        let swaps = choose_swaps(&self.state.usage, |l, e| cache.resident_slot(l, e).is_some(), self.adapt_swaps);
        drop(p);
        let p = super::original_serve_profile::span("adapt.queue");
        for swap in &swaps {
            let slot = self.cache.resident_slot(swap.layer, swap.outgoing).ok_or(Error::IdentityMismatch)?;
            let spans = self.source_spans(swap.layer, &[swap.incoming as u32])?.pop().ok_or(Error::IdentityMismatch)?;
            self.cache.swap_slot_queued(slot, Rc::clone(&self.bank), spans).map_err(|e| driver_error(&e))?;
        }
        drop(p);
        let p = super::original_serve_profile::span("adapt.arm");
        self.cache.arm_swaps().map_err(|e| driver_error(&e))?;
        drop(p);
        let _p = super::original_serve_profile::span("adapt.decay");
        let decay = adapt_tuning().2;
        for value in &mut self.state.usage {
            *value *= decay;
        }
        self.state.stats.adaptations += 1;
        self.state.stats.swaps += swaps.len() as u64;
        Ok(())
    }
}

/// `LELEKA_SERVE_SWAP_WAIT=off`: poll the adaptive swaps at a round start instead of waiting for them.
fn swap_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LELEKA_SERVE_SWAP_WAIT").is_ok_and(|v| v == "off" || v == "0"))
}

/// generate.cpp startup of the tier for the serve stack: size and open the cache after every other owner,
/// fill it from the profile through the registered bank (blocking, rank order; per-layer skips a full
/// layer's pairs, global stops at the first refusal) and read slot 0 back. `None`: the tier is off or no
/// slot fits.
pub(in crate::qwen_forward) fn open_tier<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    moe: &MoeWeightCache<'ctx>,
    config: &ExpertTierConfig,
    prefill_capacity: usize,
) -> Result<Option<(OriginalExpertCache<'ctx>, usize)>> {
    config.validate()?;
    if !config.enabled() {
        return Ok(None);
    }
    let bank = moe.original_expert_bank().ok_or(Error::IdentityMismatch)?;
    let profile = match &config.profile {
        Some(path) => Some(OriginalRankedExperts::read(path, binding)?),
        None => None,
    };
    if config.slots < 0 && config.decode_headroom_mib() < VANILLA_FREE_FLOOR_MIB as isize {
        eprintln!(
            "leleka-serve: WARNING: the VRAM reserves ({} + {} MiB) leave {} MiB free at decode after the {} MiB verifier assembly, below the {} MiB vanilla Strata runs with; the first request may not fit",
            config.reserve_mib, config.decode_reserve_mib, config.decode_headroom_mib(), VERIFIER_ASSEMBLY_MIB, VANILLA_FREE_FLOOR_MIB
        );
    }
    let options = OriginalCacheOptions {
        slots: config.effective_slots(),
        reserve_mib: config.reserve_mib.checked_add(config.decode_reserve_mib).ok_or(Error::Overflow)?,
        prefill_capacity,
        prefill_borrow: config.prefill_borrow && profile.is_some(),
        per_layer: config.per_layer,
    };
    // The MTP head is bound before the cache in this stack: nothing pending to reserve for it.
    let Some(mut cache) = original_cache_startup::open(binding, context, options, profile.as_ref(), 0)? else {
        return Ok(None);
    };
    let mut filled = 0usize;
    if let Some(profile) = profile.as_ref().filter(|p| !p.is_empty()) {
        let per_layer = cache.per_layer_admission();
        let want = if per_layer { profile.pairs().len() } else { profile.pairs().len().min(cache.slots()) };
        for &(layer, expert) in &profile.pairs()[..want] {
            let slot = cache.admit(usize::from(layer), usize::from(expert)).map_err(|e| driver_error(&e))?;
            if slot < 0 {
                if per_layer {
                    continue;
                }
                break;
            }
            let spans = moe.original_expert_spans(binding, u32::from(layer), u32::from(expert))?;
            cache.fill_slot_blocking(slot as usize, Rc::clone(&bank), spans).map_err(|e| driver_error(&e))?;
            filled += 1;
        }
        if filled > 0 {
            let (layer, expert) = profile.pairs()[0];
            let slot = usize::try_from(cache.slot_of(usize::from(layer), usize::from(expert))).map_err(|_| Error::IdentityMismatch)?;
            let spans = moe.original_expert_spans(binding, u32::from(layer), u32::from(expert))?;
            cache.verify_slot(slot, &bank, &spans).map_err(|e| driver_error(&e))?;
        }
        if config.resident_budget_gib > 0.0 && bank.pageable() {
            pin_resident_complement(&bank, &cache, profile, config.resident_budget_gib)?;
        }
    }
    Ok(Some((cache, filled)))
}

/// generate.cpp `--resident-budget-gib N` over the low-RAM (file-mapped) bank: the experts the VRAM cache does
/// not hold, in profile order, page-locked in RAM while they fit N GiB, clamped like
/// `FileExpertSource::pin_cache_complement` to `MemAvailable` less the 4 GiB headroom and a 0.25 GiB margin.
fn pin_resident_complement(
    bank: &leleka_cuda_driver::MappedExpertBank<'_>,
    cache: &OriginalExpertCache<'_>,
    profile: &OriginalRankedExperts,
    budget_gib: f64,
) -> Result<()> {
    const GIB: f64 = 1_073_741_824.0;
    #[cfg(not(target_os = "windows"))]
    let meminfo = std::fs::read_to_string("/proc/meminfo");
    // Windows: the same text, rendered from GlobalMemoryStatusEx by leleka-memory.
    #[cfg(target_os = "windows")]
    let meminfo = {
        use leleka_memory::ProcSource;
        leleka_memory::RealProc.read("/proc/meminfo")
    };
    let available = meminfo
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_ascii_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map_or(0, |kib| kib * 1024);
    // the governor's soft floor + reserve (4 GiB headroom and a 0.25 GiB margin without one)
    let room = crate::memory_governor::complement_room(available);
    let budget = ((budget_gib * GIB) as u64).min(room);
    let ranked: Vec<(u8, u32)> = profile
        .pairs()
        .iter()
        .filter(|&&(layer, expert)| cache.slot_of(usize::from(layer), usize::from(expert)) < 0)
        .map(|&(layer, expert)| (layer as u8, u32::from(expert)))
        .collect();
    let started = std::time::Instant::now();
    match bank.pin_resident(&ranked, budget) {
        Ok((held, bytes)) => eprintln!(
            "leleka-serve: resident RAM budget {:.2} GiB (asked {budget_gib:.2}, {:.2} GiB available): {held} experts the \
             VRAM cache does not hold page-locked by profile rank ({:.2} GiB) in {:.1} s; the rest read from the file",
            budget as f64 / GIB,
            available as f64 / GIB,
            bytes as f64 / GIB,
            started.elapsed().as_secs_f64()
        ),
        // #403: a budget that cannot be kept is a warning; every miss is read from the file pages instead
        Err(e) => eprintln!("leleka-serve: WARNING: the resident RAM budget cannot be kept ({e:?}); experts are read from the file"),
    }
    Ok(())
}

/// The serve stack's loan test (generate.cpp `fits_one`, fixed chunk): the prompt path's buffers for the
/// configured chunk come from the cache's last `k` slots when `0 < k` and `k + 128 <= slots`. Unlike the
/// Original the chunk is not halved to fit: the prompt executor is built for exactly this capacity.
pub(in crate::qwen_forward) fn loan_slots(cache: &OriginalExpertCache<'_>, bytes_needed: usize) -> Result<Option<usize>> {
    let k = cache.lend_slots(bytes_needed).map_err(|e| driver_error(&e))?;
    Ok((k > 0 && k.checked_add(LOAN_FLOOR).is_some_and(|n| n <= cache.slots())).then_some(k))
}

/// generate.cpp `refill`: every lent slot gets its own expert's bytes back from the bank (queued, one wait),
/// so the windows always see the whole cache. Returns the slots refilled.
pub(in crate::qwen_forward) fn refill_lent<'ctx>(
    binding: &ModelBinding,
    moe: &MoeWeightCache<'ctx>,
    cache: &mut OriginalExpertCache<'ctx>,
    known: &mut SpanCache,
    defer_wait: bool,
) -> Result<usize> {
    let cached = span_cache_enabled();
    let bank = moe.original_expert_bank().ok_or(Error::IdentityMismatch)?;
    let mut refilled = 0usize;
    for slot in 0..cache.slots() {
        let Some((layer, expert)) = cache.needs_refill(slot).map_err(|e| driver_error(&e))? else { continue };
        let span_spans = super::original_serve_profile::span("refill.spans");
        let spans = match if cached { known.get(layer, expert as u32) } else { None } {
            Some(spans) => spans,
            None => {
                let spans = moe.original_expert_spans(binding, layer as u32, expert as u32)?;
                if cached {
                    known.insert(layer, expert as u32, spans.clone());
                }
                spans
            }
        };
        drop(span_spans);
        let _span_queue = super::original_serve_profile::span("refill.queue");
        if defer_wait {
            cache.fill_slot_queued_async(slot, Rc::clone(&bank), spans).map_err(|e| driver_error(&e))?;
        } else {
            cache.fill_slot_queued(slot, Rc::clone(&bank), spans).map_err(|e| driver_error(&e))?;
        }
        refilled += 1;
    }
    if defer_wait {
        // the copies run behind the host's assembly of the decode phase; `settle_refill` waits for them before any
        // window reads the cache
        return Ok(refilled);
    }
    settle_refill(cache)?;
    Ok(refilled)
}

/// Wait for the refill copies queued by `refill_lent(.., defer_wait = true)` (a no-op when none are queued).
pub(in crate::qwen_forward) fn settle_refill(cache: &mut OriginalExpertCache<'_>) -> Result<()> {
    let _span_sync = super::original_serve_profile::span("refill.sync");
    cache.sync_queued().map_err(|e| driver_error(&e))
}

/// `LELEKA_REFILL_DEFER=on` (EXPERIMENTAL, off by default): queue the lent-slot refill inside the decode phase's assembly, after
/// its intake uploads and before the graph capture, instead of waiting for it at the end of the prompt phase. Job 902 measured
/// the earlier variant (queued at the end of the prompt phase, waited later) as no gain: the PLE seed upload waited for the same
/// DMA. The current variant has no GPU result yet (job 904), so it stays opt-in.
pub(in crate::qwen_forward) fn refill_defer_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_REFILL_DEFER").is_ok_and(|v| v == "on" || v == "1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapt_decay_outside_zero_to_one_falls_back_to_the_default_with_a_line() {
        // unset: the default, no line
        assert_eq!(adapt_decay(None), (0.7, None));
        // inside 0..=1 (both ends included): taken as given
        for (text, want) in [("0", 0.0), ("0.25", 0.25), (" 0.9 ", 0.9), ("1", 1.0), ("1.0", 1.0)] {
            assert_eq!(adapt_decay(Some(text)), (want, None), "{text}");
        }
        // above 1 (counts grow without end), below 0 (counts flip sign), not finite, not a number: default plus a line naming the knob
        for text in ["1.0001", "2", "1e30", "-0.1", "-1", "inf", "-inf", "NaN", "", "fast"] {
            let (value, line) = adapt_decay(Some(text));
            assert_eq!(value, 0.7, "{text}");
            assert!(line.is_some_and(|l| l.contains("LELEKA_ADAPT_DECAY")), "{text}");
        }
        // the decayed usage of a value in range stays finite however many adaptations ran; one above 1 would not
        let mut kept = 8.0_f32;
        let mut grown = 8.0_f32;
        for _ in 0..1000 {
            kept *= adapt_decay(Some("0.9")).0;
            grown *= 1.5;
        }
        assert!(kept.is_finite() && kept < 8.0);
        assert!(grown.is_infinite());
    }

    #[test]
    fn the_default_reserves_keep_more_free_vram_at_decode_than_vanilla_runs_with() {
        let config = ExpertTierConfig::off();
        // 700 + 300 less the 514 MiB verifier assembly
        assert_eq!(config.decode_headroom_mib(), 486);
        assert!(config.decode_headroom_mib() >= VANILLA_FREE_FLOOR_MIB as isize);
        // the opt-in 130 MiB is the vanilla floor to the MiB (700 + 130 - 514 = 316)
        let tight = ExpertTierConfig { decode_reserve_mib: 130, ..ExpertTierConfig::off() };
        assert_eq!(tight.decode_headroom_mib(), 316);
        assert!(tight.decode_headroom_mib() >= VANILLA_FREE_FLOOR_MIB as isize);
    }

    #[test]
    fn a_reserve_below_the_verifier_assembly_reports_a_negative_headroom() {
        let config = ExpertTierConfig { reserve_mib: 100, decode_reserve_mib: 100, ..ExpertTierConfig::off() };
        assert_eq!(config.decode_headroom_mib(), 200 - VERIFIER_ASSEMBLY_MIB as isize);
        assert!(config.decode_headroom_mib() < 0);
    }

    #[test]
    fn the_selection_based_ranking_picks_the_reference_swaps_in_the_same_order() {
        // xorshift: deterministic usage with many ties (small integer counts) and a random resident set per layer
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for case in 0..40 {
            let skew = 1 + case % 7;
            let usage: Vec<f32> = (0..LAYERS * EXPERTS).map(|_| ((next() % 11) as f32 / skew as f32).floor() + if next() % 5 == 0 { 0.5 } else { 0.0 }).collect();
            let resident_bits: Vec<bool> = (0..LAYERS * EXPERTS).map(|_| next() % (2 + (case % 4) as u64) != 0).collect();
            let resident = |l: usize, e: usize| resident_bits[l * EXPERTS + e];
            for max_swaps in [1usize, 5, 96, 4096] {
                let fast = choose_swaps(&usage, resident, max_swaps);
                let slow = choose_swaps_reference(&usage, resident, max_swaps);
                assert_eq!(fast.len(), slow.len(), "case {case} max {max_swaps}");
                for (a, b) in fast.iter().zip(&slow) {
                    assert_eq!((a.layer, a.incoming, a.outgoing, a.gain.to_bits()), (b.layer, b.incoming, b.outgoing, b.gain.to_bits()), "case {case} max {max_swaps}");
                }
            }
        }
    }

    #[test]
    #[ignore = "timing probe: cargo test --release -p leleka-runtime --lib choose_swaps_timing -- --ignored --nocapture"]
    fn choose_swaps_timing() {
        let mut x = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let usage: Vec<f32> = (0..LAYERS * EXPERTS).map(|_| if next() % 6 == 0 { (next() % 9) as f32 } else { 0.0 }).collect();
        let resident_bits: Vec<bool> = (0..LAYERS * EXPERTS).map(|_| next() % 100 < 46).collect();
        let resident = |l: usize, e: usize| resident_bits[l * EXPERTS + e];
        let time = |f: &dyn Fn() -> usize| {
            let t = std::time::Instant::now();
            let mut n = 0;
            for _ in 0..200 {
                n += f();
            }
            (t.elapsed().as_secs_f64() * 1e6 / 200.0, n)
        };
        let (fast, a) = time(&|| choose_swaps(&usage, resident, 96).len());
        let (slow, b) = time(&|| choose_swaps_reference(&usage, resident, 96).len());
        eprintln!("choose_swaps: new {fast:.0} us, reference {slow:.0} us per call ({a} {b})");
    }

    use super::*;

    fn row(ids: [i32; 10]) -> Vec<i32> {
        ids.to_vec()
    }

    #[test]
    fn residents_are_vram_groups_in_routing_order_and_the_rest_is_the_cpus_without_pcie() {
        let mut ids = row([5, 1, 9, 2, 3, 4, 6, 7, 8, 0]);
        ids.extend(row([9, 5, 11, 12, 13, 14, 15, 16, 17, 18]));
        let resident = |e: u32| match e {
            9 => Some(40),
            5 => Some(7),
            17 => Some(3),
            _ => None,
        };
        let s = split_group(&ids, 10, 80, resident, 0, 16).unwrap();
        // first use order: 5 (entries 0, 11), 9 (2, 10), 17 (18)
        assert_eq!(s.plan.vram(), &[(7, vec![0, 11]), (40, vec![2, 10]), (3, vec![18])]);
        assert!(s.plan.pcie().is_empty() && s.pcie_experts.is_empty());
        for (i, &kind) in s.kinds.iter().enumerate() {
            let want = if [0, 11, 2, 10, 18].contains(&i) { 0 } else { -1 };
            assert_eq!(kind, want, "entry {i}");
        }
        assert_eq!(s.plan.entries(), 5);
    }

    #[test]
    fn the_pcie_share_is_the_last_misses_in_routing_order_capped_by_staging() {
        // 10 distinct misses, pcie_frac 0.55 -> pcie_num 141, m = 10 * 141 >> 8 = 5
        let ids = row([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let none = |_: u32| None;
        let s = split_group(&ids, 10, 40, none, 141, 16).unwrap();
        assert_eq!(s.pcie_experts, vec![15, 16, 17, 18, 19]);
        assert_eq!(s.plan.pcie(), &[vec![5], vec![6], vec![7], vec![8], vec![9]]);
        assert_eq!(s.kinds, vec![-1, -1, -1, -1, -1, 1, 1, 1, 1, 1]);
        // staging holds 3: the first three of the selected tail
        let s = split_group(&ids, 10, 40, none, 141, 3).unwrap();
        assert_eq!(s.pcie_experts, vec![15, 16, 17]);
        assert_eq!(s.kinds.iter().filter(|&&k| k == 1).count(), 3);
        // pcie_num 256: every miss; 0: none
        assert_eq!(split_group(&ids, 10, 40, none, 256, 16).unwrap().pcie_experts.len(), 10);
        assert!(split_group(&ids, 10, 40, none, 0, 16).unwrap().plan.is_empty());
    }

    #[test]
    fn a_restricted_pcie_share_takes_only_eligible_misses_and_never_more_than_the_unrestricted_one() {
        // 10 misses, share 141/256 -> m = 5 of all misses; only 11, 14, 16, 17 may be staged
        let ids = row([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let none = |_: u32| None;
        let ok = |e: u32| matches!(e, 11 | 14 | 16 | 17);
        let s = split_group_pcie(&ids, 10, 40, none, 141, 16, 0, ok).unwrap();
        assert_eq!(s.pcie_experts, vec![11, 14, 16, 17], "capped by the eligible misses, routing order");
        assert_eq!(s.kinds, vec![-1, 1, -1, -1, 1, -1, 1, 1, -1, -1]);
        // a smaller share takes the last eligible misses
        let s = split_group_pcie(&ids, 10, 40, none, 64, 16, 0, ok).unwrap(); // m = 10 * 64 >> 8 = 2
        assert_eq!(s.pcie_experts, vec![16, 17]);
        // nothing eligible, nothing staged; and the unrestricted split is the old one
        assert!(split_group_pcie(&ids, 10, 40, none, 256, 16, 0, |_| false).unwrap().plan.pcie().is_empty());
        let all = split_group_pcie(&ids, 10, 40, none, 141, 16, 0, |_| true).unwrap();
        let old = split_group(&ids, 10, 40, none, 141, 16).unwrap();
        assert_eq!((all.pcie_experts, all.kinds), (old.pcie_experts, old.kinds));
        // residents and skipped experts are not eligible misses
        let resident = |e: u32| (e == 11).then_some(2usize);
        let s = split_group_pcie(&ids, 10, 40, resident, 256, 16, 0, ok).unwrap();
        assert_eq!(s.pcie_experts, vec![14, 16, 17]);
    }

    #[test]
    fn a_resident_expert_never_counts_as_a_miss_for_the_pcie_rank() {
        // 1 and 3 resident; the misses are 2, 4, 20..=25
        let padded = row([1, 2, 3, 4, 20, 21, 22, 23, 24, 25]);
        let resident = |e: u32| (e == 1 || e == 3).then_some(e as usize);
        let s = split_group(&padded, 10, 40, resident, 128, 16).unwrap();
        // 8 misses (2, 4, 20..=25), m = 8 * 128 >> 8 = 4: the last four misses in routing order
        assert_eq!(s.pcie_experts, vec![22, 23, 24, 25]);
        assert_eq!(s.plan.vram().len(), 2);
    }

    #[test]
    fn the_tail_skip_drops_missed_experts_every_token_routes_at_or_below_the_rank() {
        // row 0 ranks: 12 at 6, 30 at 7, 31 at 8, 40 (resident) at 9; row 1 ranks: 15 at 7, 12 at 8, 30 at 9
        let mut ids = row([1, 2, 3, 4, 5, 6, 12, 30, 31, 40]);
        ids.extend(row([7, 8, 9, 10, 11, 13, 14, 15, 12, 30]));
        let resident = |e: u32| (e == 40).then_some(3usize);
        let off = split_group_tail(&ids, 10, 20, resident, 0, 16, 0).unwrap();
        assert_eq!(off.skipped_experts, 0);
        assert!(off.kinds.iter().all(|&k| k != -2));
        let on = split_group_tail(&ids, 10, 20, resident, 0, 16, 7).unwrap();
        // 30: best rank min(7, 9) = 7 -> skipped (entries 7 and 19); 31: rank 8 -> skipped (entry 8); 15: rank 7 -> skipped (entry 17);
        // 12: best rank min(6, 8) = 6 < 7 -> kept in both rows (entries 6 and 18)
        assert_eq!(on.skipped_experts, 3);
        assert_eq!(on.kinds.iter().enumerate().filter(|&(_, &k)| k == -2).map(|(i, _)| i).collect::<Vec<_>>(), vec![7, 8, 17, 19]);
        assert_eq!((on.kinds[6], on.kinds[18]), (-1, -1));
        assert_eq!(on.kinds[9], 0, "a resident expert is never skipped");
        // everything else is exactly what the skip-off split produced
        for i in 0..20 {
            if on.kinds[i] != -2 {
                assert_eq!(on.kinds[i], off.kinds[i], "entry {i}");
            }
        }
        assert_eq!(on.plan.vram(), off.plan.vram());
        // rank 8: only expert 31 (rank 8 in its only row); rank 9: nothing (the rank-9 entries are resident 40 and 30, best rank 7)
        assert_eq!(split_group_tail(&ids, 10, 20, resident, 0, 16, 8).unwrap().skipped_experts, 1);
        assert_eq!(split_group_tail(&ids, 10, 20, resident, 0, 16, 9).unwrap().skipped_experts, 0);
    }

    #[test]
    fn the_tail_skip_shrinks_the_miss_count_before_the_pcie_share_is_taken() {
        // ten misses, rank 7..9 are three experts: 7 misses remain, pcie_num 141 -> m = 7 * 141 >> 8 = 3 (instead of 5 of ten)
        let ids = row([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let none = |_: u32| None;
        let s = split_group_tail(&ids, 10, 40, none, 141, 16, 7).unwrap();
        assert_eq!(s.skipped_experts, 3);
        assert_eq!(s.kinds, vec![-1, -1, -1, -1, 1, 1, 1, -2, -2, -2]);
        assert_eq!(s.pcie_experts, vec![14, 15, 16]);
        // a rank past the last slot skips nothing
        let off = split_group_tail(&ids, 10, 40, none, 141, 16, 10).unwrap();
        assert_eq!(off.skipped_experts, 0);
    }

    #[test]
    fn the_tail_skip_leaves_invalid_ids_to_the_cpu_check() {
        let ids = row([600, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let s = split_group_tail(&ids, 10, 40, |_| None, 0, 16, 1).unwrap();
        assert_eq!(s.kinds[0], -1, "an out-of-range id is never a skip: the CPU path reports it");
    }

    #[test]
    fn out_of_range_ids_stay_with_the_cpu_and_oversized_groups_are_refused() {
        let ids = row([600, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let s = split_group(&ids, 10, 40, |_| Some(1), 256, 16).unwrap();
        assert_eq!(s.kinds[0], -1);
        assert!(split_group(&ids, 10, 5, |_| None, 0, 16).is_err());
        assert!(split_group(&vec![0; 130], 10, 200, |_| None, 0, 16).is_err());
        assert!(split_group(&ids[..9], 10, 40, |_| None, 0, 16).is_err());
    }

    #[test]
    fn swaps_take_the_most_routed_misses_over_the_least_routed_residents() {
        let mut usage = vec![0.0f32; LAYERS * EXPERTS];
        // layer 2: residents 0 (5.0), 1 (0.5), 2 (3.0); candidates 10 (9.0), 11 (2.5), 12 (1.9: below 2)
        for (e, u) in [(0, 5.0), (1, 0.5), (2, 3.0), (10, 9.0), (11, 2.5), (12, 1.9)] {
            usage[2 * EXPERTS + e] = u;
        }
        // layer 7: resident 4 (0.0), candidate 30 (2.0: the least count a candidate may have)
        usage[7 * EXPERTS + 30] = 2.0;
        let resident = |l: usize, e: usize| (l == 2 && e < 3) || (l == 7 && e == 4);
        let swaps = choose_swaps(&usage, resident, 96);
        // layer 2 pairs: (10, 1) gain 8.5; (11, 2): 2.5 < 3.0 + 1.5 stops; layer 7: (30, 4) gain 2.0
        assert_eq!(swaps.len(), 2);
        assert_eq!((swaps[0].layer, swaps[0].incoming, swaps[0].outgoing), (2, 10, 1));
        assert_eq!((swaps[1].layer, swaps[1].incoming, swaps[1].outgoing), (7, 30, 4));
        assert_eq!(choose_swaps(&usage, resident, 1).len(), 1);
        // no resident in a layer: no swap there (a native pack's cache only changes through its profile)
        assert!(choose_swaps(&usage, |_, _| false, 96).is_empty());
    }

    #[test]
    fn the_lag_controller_lowers_the_share_when_the_copies_land_last_and_probes_up_when_they_land_first() {
        let mut c = PcieLag { num: 141, lag_us: 0.0, groups: 0, ema_us: None, rounds_since_up: 0 };
        // the PCIe leg finishes 200 us after the CPU leg on average: the share drops by 10
        c.lag_us = 200.0 * 48.0;
        c.groups = 48;
        c.round();
        assert_eq!(c.pcie_num(), 131);
        // too few measured groups: nothing moves
        c.lag_us = 9999.0;
        c.groups = 3;
        c.round();
        assert_eq!(c.pcie_num(), 131);
        // copies always first: after three quiet rounds the share rises by 3
        let mut c = PcieLag { num: 100, lag_us: 0.0, groups: 0, ema_us: None, rounds_since_up: 0 };
        for _ in 0..3 {
            c.groups = 20;
            c.round();
        }
        assert_eq!(c.pcie_num(), 103);
        // the share stays inside its bounds
        let mut c = PcieLag { num: PcieLag::MIN, lag_us: 0.0, groups: 0, ema_us: None, rounds_since_up: 0 };
        c.lag_us = 1e6;
        c.groups = 10;
        c.round();
        assert_eq!(c.pcie_num(), PcieLag::MIN);
    }

    #[test]
    fn the_pcie_mode_auto_is_dma_and_the_kernel_needs_device_aliases() {
        // auto: DMA staging (this port's default; generate.cpp's is the copy kernel), the kernel only on request
        assert_eq!(PcieMode::Auto.graph_mode(false, true), Some(0));
        assert_eq!(PcieMode::Auto.graph_mode(true, true), Some(0));
        assert_eq!(PcieMode::Auto.graph_mode(false, false), Some(0));
        assert_eq!(PcieMode::Kernel.graph_mode(false, true), Some(2));
        assert_eq!(PcieMode::Kernel.graph_mode(true, true), None);
        assert_eq!(PcieMode::Dma.graph_mode(false, true), Some(0));
        assert_eq!(ExpertTierConfig::off().pcie_mode, PcieMode::Auto);
    }

    #[test]
    fn the_configuration_is_off_by_default_and_refuses_what_it_cannot_honour() {
        let off = ExpertTierConfig::off();
        assert!(!off.enabled() && off.validate().is_ok() && off.pcie_num() == 115);
        // the prompt-routing seed is an opt-in experiment
        assert_eq!((off.seed_swaps, off.seed_keep, off.seed_usage, off.seed_decay), (0, 0.0, 0.0, 1.0));
        assert!(ExpertTierConfig { seed_keep: -1.0, ..off.clone() }.validate().is_err());
        let with_profile = ExpertTierConfig { profile: Some("p.bin".into()), ..off.clone() };
        assert!(with_profile.enabled());
        assert_eq!(with_profile.effective_slots(), -1);
        assert_eq!(ExpertTierConfig { slots: 2048, ..off.clone() }.effective_slots(), 2048);
        assert_eq!(ExpertTierConfig { pcie_frac: 0.55, ..off.clone() }.pcie_num(), 141);
        // the default share needs a pinned source; an operator's share applies to a pageable bank too
        assert_eq!(off.pcie_num_for(false), 115);
        assert_eq!(off.pcie_num_for(true), 0);
        assert_eq!(ExpertTierConfig { pcie_frac: 0.3, pcie_frac_set: true, ..off.clone() }.pcie_num_for(true), 77);
        assert_eq!(ExpertTierConfig { pcie_frac: 1.0, ..off.clone() }.pcie_num(), 256);
        assert!(ExpertTierConfig { slots: -2, ..off.clone() }.validate().is_err());
        assert!(ExpertTierConfig { pcie_frac: 1.5, ..off.clone() }.validate().is_err());
        assert!(ExpertTierConfig { pcie_frac: f64::NAN, ..off.clone() }.validate().is_err());
        assert!(!ExpertTierConfig { adapt_every: 0, ..off.clone() }.adaptive());
        assert!(ResidencyState::new(&ExpertTierConfig { adapt_swaps: 0, ..off.clone() }).usage.is_empty());
        assert_eq!(ResidencyState::new(&off).usage.len(), LAYERS * EXPERTS);
    }
}
