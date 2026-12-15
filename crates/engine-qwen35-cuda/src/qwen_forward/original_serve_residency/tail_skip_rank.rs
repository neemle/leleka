//! Configuration of the VRAM expert tier: ExpertTierConfig (slots, reserves, PCIe share and mode, adaptation, seed;
//! defaults, validation, `LELEKA_ORIGINAL_SERVE_*` switches) and the route tail-skip rank of a decode phase.

use super::{
    AdaptTuning, AtomicU32, EnvSource, Error, ExpertTierConfig, Ordering, OriginalExpertCache, PathBuf, PcieMode,
    Result, TAIL_SKIP_RANK, TAIL_UNRESOLVED, VERIFIER_ASSEMBLY_MIB, strata_pcie_auto,
};
#[cfg(test)]
use super::{GroupSplit, PcieSplitPolicy, RoutedGroup, split_group_pcie};
use crate::model_binding::weight_binding::RoutedShape;
use crate::settings::MemorySettings;
use leleka_cuda_driver::{MAX_EXPERTS, MAX_LAYERS, MAX_SELECTED};

/// The tail-skip rank in force (0 = off): the environment, read once, unless a replay arm set it.
pub(crate) fn tail_skip_rank(memory: &MemorySettings) -> u32 {
    let rank = TAIL_SKIP_RANK.load(Ordering::Relaxed);
    if rank != TAIL_UNRESOLVED {
        return rank;
    }
    // a rank at or above a model's experts per token never skips anything, so the widest model bounds it
    let rank = memory.route_tail_skip.filter(|r| (1..MAX_SELECTED).contains(r)).unwrap_or(0);
    TAIL_SKIP_RANK.store(rank, Ordering::Relaxed);
    rank
}
/// Set the rank of an A/B arm of the replay harness (`adaptive@0+tail7`; 0 or out of range = off); `None` goes back to
/// the environment.
#[cfg(test)]
pub(crate) fn set_tail_skip_arm(rank: Option<u32>) {
    TAIL_SKIP_RANK
        .store(rank.map_or(TAIL_UNRESOLVED, |r| if (1..MAX_SELECTED).contains(&r) { r } else { 0 }), Ordering::Relaxed);
}
/// The rank this decode phase uses: `tail_skip_rank()` unless the cache holds at least the configured share of all
/// experts.
pub(crate) fn effective_tail_rank(cache: &OriginalExpertCache<'_>, memory: &MemorySettings, shape: RoutedShape) -> u32 {
    let rank = tail_skip_rank(memory);
    if rank == 0 {
        return 0;
    }
    let cached: usize =
        (0..shape.layers).map(|l| (0..shape.experts).filter(|&e| cache.resident_slot(l, e).is_some()).count()).sum();
    let percent = 100.0 * cached as f64 / shape.table_len() as f64;
    let limit = memory.route_tail_skip_max_cached;
    let effective = if percent >= limit { 0 } else { rank };
    announce_once(effective, (rank, percent, limit));
    effective
}
/// One line when the effective rank changes: off above the cached share, or on (the output changes).
fn announce_once(effective: u32, (rank, percent, limit): (u32, f64, f64)) {
    static ANNOUNCED: AtomicU32 = AtomicU32::new(TAIL_UNRESOLVED);
    if ANNOUNCED.swap(effective, Ordering::Relaxed) == effective {
        return;
    }
    if effective == 0 {
        eprintln!(
            "leleka-serve: route tail skip {rank} is OFF: {percent:.1}% of the experts are in VRAM \
             (limit {limit:.0}%)"
        );
    } else {
        eprintln!(
            "leleka-serve: EXPERIMENTAL route tail skip is ON (LELEKA_ROUTE_TAIL_SKIP={rank}, {percent:.1}% of \
             the experts in VRAM): a missed expert every token of a window routes at rank {rank} or lower is \
             skipped; the OUTPUT CHANGES"
        );
    }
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
impl ExpertTierConfig {
    /// Free VRAM the reserves leave at the start of a decode phase, worst case (the cache's quota rounding only adds
    /// to it): the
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
            decode_reserve_mib: 300,
            pcie_frac: 0.45,
            pcie_frac_set: false,
            slots_set: false,
            cpu_expert_tier: true,
            pcie_mode: PcieMode::Auto,
            strata_pcie_auto: None,
            adapt_every: 4,
            adapt_swaps: 96,
            adapt_tuning: AdaptTuning::default(),
            prefill_borrow: true,
            resident_budget_gib: 0.0,
            seed_swaps: 0,
            seed_keep: 0.0,
            seed_usage: 0.0,
            seed_decay: 1.0,
            seed_max_rows: 0,
            residency_override: None,
            warm_rate_override_mib_s: None,
            model_profile: None,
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
        if self.cache_shape_invalid() || self.seed_invalid() {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn cache_shape_invalid(&self) -> bool {
        self.slots < -1
            || !self.pcie_frac.is_finite()
            || !(0.0..=1.0).contains(&self.pcie_frac)
            || self.adapt_swaps > 4096
            || self.warm_rate_override_mib_s == Some(0)
            || !self.resident_budget_gib.is_finite()
            || self.resident_budget_gib < 0.0
    }
    fn seed_invalid(&self) -> bool {
        !self.seed_keep.is_finite()
            || self.seed_keep < 0.0
            || !self.seed_usage.is_finite()
            || self.seed_usage < 0.0
            || !(0.0..=1.0).contains(&self.seed_decay)
            || self.seed_swaps > (MAX_LAYERS * MAX_EXPERTS) as usize
    }
    /// `pcie_num = clamp(round(pcie_frac * 256), 0, 256)`.
    pub(crate) fn pcie_num(&self) -> u32 {
        (self.pcie_frac * 256.0 + 0.5).clamp(0.0, 256.0) as u32
    }
    /// `pcie_num` for the bank the tier reads: the default share needs a registered (pinned, aliased) source; a
    /// pageable mapped bank takes 0 unless the operator set a share, or no CPU kernels can compute the misses.
    pub(crate) fn pcie_num_for(&self, pageable_source: bool) -> u32 {
        let leave_to_cpu = pageable_source && !self.pcie_frac_set && self.cpu_expert_tier;
        if leave_to_cpu { 0 } else { self.pcie_num() }
    }
    pub(crate) fn adaptive(&self) -> bool {
        self.adapt_every > 0 && self.adapt_swaps > 0
    }
    /// The serve stack's environment switches (also the smoke's), read from the real environment: the tools and tests
    /// that are their own composition root. The engine reads them from its settings with `from_source`.
    #[cfg(test)]
    pub(crate) fn from_environment() -> Result<Self> {
        Self::from_source(crate::settings::Settings::from_environment().env())
    }
    /// The serve stack's environment switches: `LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS`
    /// (`auto` | N), `_EXPERT_PROFILE` (path), `_EXPERT_PER_LAYER` (`yes`), `_VRAM_RESERVE_MIB`,
    /// `_DECODE_RESERVE_MIB`, `_PCIE_FRAC`, `_ADAPT_EVERY`, `_ADAPT_SWAPS`, `_PREFILL_BORROW` (`no`).
    /// A value that does not parse is refused, never ignored. Read from `env`.
    pub(crate) fn from_source(env: &impl EnvSource) -> Result<Self> {
        let mut config = Self::off();
        config.read_placement(env)?;
        config.read_pcie(env)?;
        config.read_strata_pcie_auto(env)?;
        config.read_adaptation(env)?;
        config.read_seed(env)?;
        config.read_seed_shape(env)?;
        config.validate()?;
        Ok(config)
    }
    fn read_placement(&mut self, env: &impl EnvSource) -> Result<()> {
        if let Some(v) = serve_var(env, "EXPERT_SLOTS") {
            self.slots = if v == "auto" { -1 } else { v.parse().map_err(|_| Error::InvalidDimension)? };
            self.slots_set = true;
        }
        self.profile = env.get_os("LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE").map(PathBuf::from);
        if let Some(v) = serve_var(env, "EXPERT_PER_LAYER") {
            self.per_layer = matches!(v.as_str(), "yes" | "1" | "on");
        }
        self.read_profile_overrides(env)?;
        read_number(env, "VRAM_RESERVE_MIB", &mut self.reserve_mib)?;
        read_number(env, "DECODE_RESERVE_MIB", &mut self.decode_reserve_mib)
    }
    /// The test overrides of the model profile's placement values (residency mode, warm pace, launch context).
    fn read_profile_overrides(&mut self, env: &impl EnvSource) -> Result<()> {
        if let Some(v) = serve_var(env, "EXPERT_RESIDENCY") {
            self.residency_override = Some(match v.as_str() {
                "auto" => leleka_cuda_driver::ExpertResidency::Auto,
                "all" => leleka_cuda_driver::ExpertResidency::All,
                "subset" => leleka_cuda_driver::ExpertResidency::Subset,
                _ => return Err(Error::InvalidDimension),
            });
        }
        if let Some(v) = serve_var(env, "WARM_MIB_S") {
            self.warm_rate_override_mib_s = Some(v.parse().map_err(|_| Error::InvalidDimension)?);
        }
        self.model_profile = env.get_os(crate::host_profile::OPERATOR_PROFILE_VARIABLE).map(PathBuf::from);
        Ok(())
    }
    fn read_pcie(&mut self, env: &impl EnvSource) -> Result<()> {
        if let Some(v) = serve_var(env, "PCIE_FRAC") {
            self.pcie_frac = v.parse().map_err(|_| Error::InvalidDimension)?;
            self.pcie_frac_set = true;
        }
        if let Some(v) = serve_var(env, "PCIE_MODE") {
            self.pcie_mode = match v.as_str() {
                "auto" => PcieMode::Auto,
                "dma" => PcieMode::Dma,
                "kernel" => PcieMode::Kernel,
                _ => return Err(Error::InvalidDimension),
            };
        }
        Ok(())
    }
    /// `_PCIE_AUTO` (`on` | `off`, also `yes`/`1` and `no`/`0`; anything else is refused) with `_PCIE_LINK_GBPS`
    /// (a bandwidth above 0 and up to 1000, checked even while the switch is off).
    fn read_strata_pcie_auto(&mut self, env: &impl EnvSource) -> Result<()> {
        let link = match serve_var(env, "PCIE_LINK_GBPS") {
            Some(v) => v.parse::<f64>().map_err(|_| Error::InvalidDimension)?,
            None => strata_pcie_auto::DEFAULT_LINK_GBPS,
        };
        if !(link > 0.0 && link <= 1000.0) {
            return Err(Error::InvalidDimension);
        }
        self.strata_pcie_auto = match serve_var(env, "PCIE_AUTO").as_deref() {
            None | Some("off" | "no" | "0") => None,
            Some("on" | "yes" | "1") => Some(link),
            Some(_) => return Err(Error::InvalidDimension),
        };
        Ok(())
    }
    fn read_adaptation(&mut self, env: &impl EnvSource) -> Result<()> {
        if let Some(v) = serve_var(env, "ADAPT_EVERY") {
            self.adapt_every = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = serve_var(env, "ADAPT_SWAPS") {
            self.adapt_swaps = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        self.adapt_tuning = AdaptTuning::from_settings(&MemorySettings::from_source(env));
        if let Some(v) = serve_var(env, "PREFILL_BORROW") {
            self.prefill_borrow = !matches!(v.as_str(), "no" | "0" | "off");
        }
        if let Some(v) = serve_var(env, "RESIDENT_BUDGET_GIB") {
            self.resident_budget_gib = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        Ok(())
    }
    fn read_seed(&mut self, env: &impl EnvSource) -> Result<()> {
        // Default ON (operator decision: long-running agent sessions; a fresh process starts from the prompt's own
        // routing). `LELEKA_ORIGINAL_SERVE_SEED=off` restores the plain profile start.
        self.seed_swaps = super::super::original_serve_seed::DEFAULT_SEED_SWAPS;
        if let Some(v) = serve_var(env, "SEED") {
            self.seed_swaps = match v.as_str() {
                "off" | "no" | "0" => 0,
                "on" | "yes" => super::super::original_serve_seed::DEFAULT_SEED_SWAPS,
                n => n.parse().map_err(|_| Error::InvalidDimension)?,
            };
        }
        Ok(())
    }
    fn read_seed_shape(&mut self, env: &impl EnvSource) -> Result<()> {
        if let Some(v) = serve_var(env, "SEED_KEEP") {
            self.seed_keep = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = serve_var(env, "SEED_USAGE") {
            self.seed_usage = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = serve_var(env, "SEED_DECAY") {
            self.seed_decay = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        if let Some(v) = serve_var(env, "SEED_MAX_ROWS") {
            self.seed_max_rows = v.parse().map_err(|_| Error::InvalidDimension)?;
        }
        Ok(())
    }
}
/// `LELEKA_ORIGINAL_SERVE_<name>` read from `env`.
fn serve_var(env: &impl EnvSource, name: &str) -> Option<String> {
    env.get(&format!("LELEKA_ORIGINAL_SERVE_{name}"))
}
fn read_number(env: &impl EnvSource, name: &str, into: &mut usize) -> Result<()> {
    if let Some(v) = serve_var(env, name) {
        *into = v.parse().map_err(|_| Error::InvalidDimension)?;
    }
    Ok(())
}

/// expert_source.cpp `expert_pool_dispatch_multi`, the GPU share: `ids` are the group's `rows * k` routed
/// ids, `resident(e)` the VRAM slot of expert `e` of this layer, `pcie_num` the PCIe share in 256ths (0: no
/// PCIe), `staging` the group's staging blobs. `cap` is the window's plan capacity (`max_t * k`).
#[cfg(test)]
pub(in crate::qwen_forward) fn split_group(
    group: RoutedGroup<'_>,
    resident: impl Fn(u32) -> Option<usize>,
    pcie_num: u32,
    staging: usize,
) -> Result<GroupSplit> {
    split_group_tail(group, resident, PcieSplitPolicy { pcie_num, staging, tail_rank: 0 })
}

/// `split_group` with the route tail skip: `tail_rank > 0` (1..k) leaves out every missed expert whose best rank over
/// the
/// entries that route it is at least `tail_rank` (expert_source.cpp `STRATA_ROUTE_TAIL_SKIP`); its entries are kind
/// -2: not
/// in the plan, not staged, not computed. They are taken out of the miss count before the PCIe share is rounded.
#[cfg(test)]
pub(in crate::qwen_forward) fn split_group_tail(
    group: RoutedGroup<'_>,
    resident: impl Fn(u32) -> Option<usize>,
    policy: PcieSplitPolicy,
) -> Result<GroupSplit> {
    split_group_pcie(group, resident, policy, |_| true)
}
