//! GpuExpertPool as an `OriginalServePool`: runs a window group (split into VRAM, PCIe and CPU shares, plan published
//! before the CPU starts), applies and begins the adaptive swaps, and fetches the source spans of PCIe experts.

use super::{
    CpuExpertPool, Error, GpuExpertPool, GroupSplit, MappedExpertBank, ModelBinding, MoeWeightCache, OriginalGpuStream,
    OriginalServePool, OriginalVerifyCpuRows, OriginalVerifyCpuSink, OriginalVerifyPcieSource, PcieAuto, PcieLag,
    PcieSplitPolicy, Rc, ResidentExpertBankSpan, Result, RoutedGroup, SpanCache, StrataPcieAuto, Swap, SwapCap,
    SwapSources, TieOrder, choose_swaps_by, driver_error, split_group_pcie,
};

/// The source spans of `experts` of `layer`, in order: from the cache when seen before, else through the CPU
/// tier's admission (or the binding's own scan on the legacy path) and remembered.
pub(in super::super) fn source_spans(
    sources: &mut SwapSources<'_, '_, '_>,
    bank: &MappedExpertBank<'_>,
    layer: usize,
    experts: &[u32],
) -> Result<Vec<[ResidentExpertBankSpan; 3]>> {
    let cached = sources.binding.settings().memory.span_cache;
    let fetch = experts_to_fetch(sources.known, layer, experts, cached);
    let mut fetched: Vec<[ResidentExpertBankSpan; 3]> = Vec::new();
    fetched.try_reserve_exact(fetch.len()).map_err(|_| Error::InputAllocation)?;
    if !fetch.is_empty() {
        fetch_spans(&mut fetched, (&mut *sources.cpu, bank), (sources.moe, sources.binding), (layer, &fetch))?;
    }
    if !cached {
        return Ok(fetched);
    }
    for (&e, spans_of) in fetch.iter().zip(fetched) {
        sources.known.insert(layer, e, spans_of);
    }
    let mut spans = Vec::new();
    spans.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
    for &e in experts {
        spans.push(sources.known.get(layer, e).ok_or(Error::IdentityMismatch)?);
    }
    Ok(spans)
}
fn experts_to_fetch(known: &SpanCache, layer: usize, experts: &[u32], cached: bool) -> Vec<u32> {
    if cached { experts.iter().copied().filter(|&e| !known.contains(layer, e)).collect() } else { experts.to_vec() }
}
fn fetch_spans(
    fetched: &mut Vec<[ResidentExpertBankSpan; 3]>,
    (cpu, bank): (&mut CpuExpertPool<'_>, &MappedExpertBank<'_>),
    (moe, binding): (&MoeWeightCache<'_>, &ModelBinding),
    (layer, fetch): (usize, &[u32]),
) -> Result<()> {
    // The direct CPU tier's admission (one fence per group, rows scanned once per expert) serves the
    // PCIe sources too; the legacy path keeps the per-expert full scan.
    match cpu.admitted_spans(layer as u32, fetch) {
        Some(admitted) => {
            for spans_of in admitted? {
                if !bank.eligible(&spans_of) {
                    return Err(Error::IdentityMismatch);
                }
                fetched.push(spans_of);
            }
        }
        None => {
            for &e in fetch {
                fetched.push(moe.original_expert_spans(binding, layer as u32, e)?);
            }
        }
    }
    Ok(())
}
impl<'ctx> OriginalServePool<'ctx> for GpuExpertPool<'_, '_, 'ctx> {
    fn run_group(
        &mut self,
        rows: OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, 'ctx>,
        copy: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let layer = self.admit_group(&rows)?;
        let mut clock = super::super::original_serve_pool::window_trace::now();
        self.note_usage(layer, &rows);
        let split = self.split_group(layer, &rows, sink, &mut clock)?;
        let spans = self.fetch_pcie_spans(layer, &split, &mut clock)?;
        self.publish_plan(sink, copy, (&split, &spans))?;
        let include = self.tally_group(&split);
        self.prime_lookahead(layer);
        super::super::original_serve_pool::window_trace::lap(
            super::super::original_serve_pool::window_trace::GPU_SPLIT,
            &mut clock,
        );
        let _p = super::super::original_serve_profile::span("pool.cpu");
        let ran = self.cpu.run_entries(rows, sink, Some(&include));
        if ran.is_ok() {
            self.measure_pcie_lag(sink, &split);
            self.note_cpu_pool_work();
        }
        ran
    }
    fn apply_pending(&mut self) -> Result<()> {
        if !self.state.pcie_auto_checked {
            self.state.pcie_auto_checked = true;
            let memory = &self.binding.settings().memory;
            self.state.pcie_auto = PcieAuto::from_settings(self.pcie_num, memory);
            self.state.pcie_lag = PcieLag::from_settings(self.pcie_num, memory);
            self.start_strata_pcie_auto();
        }
        if let Some(auto) = self.state.pcie_auto.as_mut() {
            auto.round();
        }
        if let Some(lag) = self.state.pcie_lag.as_mut() {
            lag.round();
        }
        self.end_strata_pcie_round();
        // The swaps issued beside the previous commit land before this window (`apply_pending(true)`): their copies
        // would otherwise read host memory while the CPU pool streams its experts (job 803: the overlap costs the CPU
        // share more than the wait), and the resident set no longer depends on when the copies finished.
        // LELEKA_SERVE_SWAP_WAIT=off polls instead (generate.cpp `apply_pending(false)`).
        if self.binding.settings().memory.swap_wait {
            return self.cache.wait_swaps().map_err(|e| driver_error(&e));
        }
        note_swap_poll();
        self.cache.poll_swaps().map(|_| ()).map_err(|e| driver_error(&e))
    }
    fn begin_adaptation(&mut self, next_round: u64) -> Result<()> {
        let stats = self.state.stats;
        self.state.marks.push([stats.vram_entries, stats.pcie_entries, stats.cpu_entries]);
        if self.state.usage.is_empty()
            || self.adapt_every == 0
            || !next_round.is_multiple_of(u64::from(self.adapt_every))
        {
            return Ok(());
        }
        // `if (!pending.empty()) return true;`: the previous swaps are still in flight (no decay either)
        if self.cache.swaps_pending() {
            return Ok(());
        }
        let swaps = self.queue_swaps()?;
        let p = super::super::original_serve_profile::span("adapt.arm");
        self.cache.arm_swaps().map_err(|e| driver_error(&e))?;
        drop(p);
        let _p = super::super::original_serve_profile::span("adapt.decay");
        let decay = self.adapt_tuning.decay;
        for value in &mut self.state.usage {
            *value *= decay;
        }
        self.state.stats.adaptations += 1;
        self.state.stats.swaps += swaps.len() as u64;
        Ok(())
    }
    fn swap_copies_running(&self) -> bool {
        self.cache.swap_copies_running()
    }
}

/// `LELEKA_SERVE_SWAP_WAIT=off` on the operator log, once per process (the A/B runner's arm guard reads it).
fn note_swap_poll() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("leleka-serve swap-wait: off (the adaptive swaps are polled at a round start)"));
}

impl<'ctx> GpuExpertPool<'_, '_, 'ctx> {
    fn admit_group(&self, rows: &OriginalVerifyCpuRows<'_>) -> Result<usize> {
        let (layer, shape) = (rows.layer, self.state.shape);
        if layer >= shape.layers || rows.ids.is_empty() || rows.ids.len().rem_euclid(shape.selected) != 0 {
            return Err(Error::InvalidDimension);
        }
        Ok(layer)
    }
    fn note_usage(&mut self, layer: usize, rows: &OriginalVerifyCpuRows<'_>) {
        self.state.record_routing(layer, rows.ids, rows.route_weights);
        let experts = self.state.shape.experts;
        if !self.state.usage.is_empty() {
            for &e in rows.ids {
                if (0..experts as i32).contains(&e) {
                    self.state.usage[layer * experts + e as usize] += 1.0;
                }
            }
        }
    }
    fn split_group(
        &mut self,
        layer: usize,
        rows: &OriginalVerifyCpuRows<'_>,
        sink: &OriginalVerifyCpuSink<'_, 'ctx>,
        clock: &mut Option<std::time::Instant>,
    ) -> Result<GroupSplit> {
        let profile_split = super::super::original_serve_profile::span("pool.split");
        let cache = &*self.cache;
        let locked = &self.pcie_locked;
        let shape = self.state.shape;
        let split = split_group_pcie(
            RoutedGroup::new(rows.ids, shape, sink.plan_capacity()),
            |e| cache.resident_slot(layer, e as usize),
            PcieSplitPolicy {
                pcie_num: self.current_pcie_num(),
                staging: sink.staging_capacity(),
                tail_rank: self.tail_rank,
            },
            |e| locked.is_empty() || locked.get(layer * shape.experts + e as usize).copied().unwrap_or(false),
        )?;
        self.count_misses(&split);
        super::super::original_serve_pool::window_trace::lap(
            super::super::original_serve_pool::window_trace::GPU_SPLIT,
            clock,
        );
        drop(profile_split);
        Ok(split)
    }
    /// The misses (CPU and PCIe entries) of a split, for the PCIe share controller.
    fn count_misses(&mut self, split: &GroupSplit) {
        if let Some(auto) = self.state.pcie_auto.as_mut() {
            auto.add_misses(split.kinds.iter().filter(|&&k| k == -1 || k == 1).count());
        }
    }
    /// The PCIe share in 256ths: Strata's `PcieAuto` (`LELEKA_ORIGINAL_SERVE_PCIE_AUTO`), else the lag controller's,
    /// else the hill climber's, else the configured one.
    fn current_pcie_num(&self) -> u32 {
        let state = &*self.state;
        state
            .strata_pcie_auto
            .as_ref()
            .map(StrataPcieAuto::pcie_num)
            .or_else(|| state.pcie_lag.as_ref().map(PcieLag::pcie_num))
            .or_else(|| state.pcie_auto.as_ref().map(PcieAuto::pcie_num))
            .unwrap_or(self.pcie_num)
    }
    fn fetch_pcie_spans(
        &mut self,
        layer: usize,
        split: &GroupSplit,
        clock: &mut Option<std::time::Instant>,
    ) -> Result<Vec<[ResidentExpertBankSpan; 3]>> {
        let profile_spans = super::super::original_serve_profile::span("pool.spans");
        let spans = self.source_spans(layer, &split.pcie_experts)?;
        super::super::original_serve_pool::window_trace::lap(
            super::super::original_serve_pool::window_trace::PCIE_SPANS,
            clock,
        );
        super::super::original_serve_pool::window_trace::add(
            super::super::original_serve_pool::window_trace::PCIE_EXPERTS,
            split.pcie_experts.len() as f64,
        );
        drop(profile_spans);
        Ok(spans)
    }
    fn publish_plan(
        &mut self,
        sink: &mut OriginalVerifyCpuSink<'_, 'ctx>,
        copy: &mut OriginalGpuStream<'ctx>,
        (split, spans): (&GroupSplit, &[[ResidentExpertBankSpan; 3]]),
    ) -> Result<()> {
        let profile_publish = super::super::original_serve_profile::span("pool.publish_plan");
        let cache = &*self.cache;
        let pcie = (self.pcie_num > 0).then_some(OriginalVerifyPcieSource { bank: &self.bank, spans });
        sink.publish_gpu_plan(&split.plan, cache, pcie, copy).map_err(|e| driver_error(&e))?;
        drop(profile_publish);
        Ok(())
    }
    /// The entries the CPU computes (the GPU's and the skipped ones are written as zeros: the window's copy kernel
    /// takes a skipped entry from the mapped sink, so its zero row is its contribution), and the group's tallies.
    fn tally_group(&mut self, split: &GroupSplit) -> Vec<bool> {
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
        include
    }
    fn prime_lookahead(&mut self, layer: usize) {
        if self.cpu.lookahead_running() && layer + 1 < self.state.shape.layers {
            let cache = &*self.cache;
            let next = layer + 1;
            self.cpu.set_next_resident(|e| cache.resident_slot(next, e).is_some());
        }
    }
    fn measure_pcie_lag(&mut self, sink: &OriginalVerifyCpuSink<'_, 'ctx>, split: &GroupSplit) {
        if !split.pcie_experts.is_empty() {
            if let Some(lag) = self.state.pcie_lag.as_mut() {
                lag.measure(|| sink.copies_landed().unwrap_or(true));
            }
        }
    }
    /// How equal-gain swaps compete for the cap: the port's low-layer-first order unless `LELEKA_ADAPT_TIE_SPREAD`.
    fn tie_order(&self) -> TieOrder {
        if self.binding.settings().memory.adapt_tie_spread {
            TieOrder::SpreadLayers { round: self.state.stats.adaptations }
        } else {
            TieOrder::LowLayerFirst
        }
    }
    /// The adaptive swaps chosen from the usage counts and queued onto the cache.
    fn queue_swaps(&mut self) -> Result<Vec<Swap>> {
        let cache = &*self.cache;
        let p = super::super::original_serve_profile::span("adapt.choose");
        let ties = self.tie_order();
        let cap = SwapCap { max_swaps: self.adapt_swaps, ties, tuning: self.adapt_tuning };
        let shape = self.state.shape;
        let swaps = choose_swaps_by(shape, &self.state.usage, |l, e| cache.resident_slot(l, e).is_some(), cap);
        drop(p);
        let resident = |l, e| cache.resident_slot(l, e).is_some();
        super::cross_layer_potential::record(
            shape,
            &self.state.usage,
            resident,
            (self.adapt_tuning, self.binding.settings().diagnostics.profile_tier_cross),
        );
        let p = super::super::original_serve_profile::span("adapt.queue");
        for swap in &swaps {
            let slot = self.cache.resident_slot(swap.layer, swap.outgoing).ok_or(Error::IdentityMismatch)?;
            let spans = self.source_spans(swap.layer, &[swap.incoming as u32])?.pop().ok_or(Error::IdentityMismatch)?;
            self.cache.swap_slot_queued(slot, Rc::clone(&self.bank), spans).map_err(|e| driver_error(&e))?;
        }
        drop(p);
        Ok(swaps)
    }
}
