//! Moved out of the parent module by STRA-338: fn source_spans, impl OriginalServePool_for_GpuExpertPool, fn swap_wait.

#[allow(unused_imports)]
use super::*;

/// The source spans of `experts` of `layer`, in order: from the cache when seen before, else through the CPU
/// tier's admission (or the binding's own scan on the legacy path) and remembered.
pub(in super::super) fn source_spans(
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
        let mut clock = super::super::original_serve_pool::window_trace::now();
        self.state.record_routing(layer, rows.ids, rows.route_weights);
        if !self.state.usage.is_empty() {
            for &e in rows.ids {
                if (0..EXPERTS as i32).contains(&e) {
                    self.state.usage[layer * EXPERTS + e as usize] += 1.0;
                }
            }
        }
        let profile_split = super::super::original_serve_profile::span("pool.split");
        let cache = &*self.cache;
        let locked = &self.pcie_locked;
        let split = split_group_pcie(
            rows.ids,
            TOP_K,
            sink.plan_capacity(),
            |e| cache.resident_slot(layer, e as usize),
            self.state
                .pcie_lag
                .as_ref()
                .map(PcieLag::pcie_num)
                .or_else(|| self.state.pcie_auto.as_ref().map(PcieAuto::pcie_num))
                .unwrap_or(self.pcie_num),
            sink.staging_capacity(),
            self.tail_rank,
            |e| locked.is_empty() || locked.get(layer * EXPERTS + e as usize).copied().unwrap_or(false),
        )?;
        if let Some(auto) = self.state.pcie_auto.as_mut() {
            auto.add_misses(split.kinds.iter().filter(|&&k| k == -1 || k == 1).count());
        }
        super::super::original_serve_pool::window_trace::lap(
            super::super::original_serve_pool::window_trace::GPU_SPLIT,
            &mut clock,
        );
        drop(profile_split);
        let profile_spans = super::super::original_serve_profile::span("pool.spans");
        let spans = source_spans(
            &mut *self.cpu,
            &self.bank,
            self.moe,
            self.binding,
            &mut self.state.spans,
            layer,
            &split.pcie_experts,
        )?;
        super::super::original_serve_pool::window_trace::lap(
            super::super::original_serve_pool::window_trace::PCIE_SPANS,
            &mut clock,
        );
        super::super::original_serve_pool::window_trace::add(
            super::super::original_serve_pool::window_trace::PCIE_EXPERTS,
            split.pcie_experts.len() as f64,
        );
        drop(profile_spans);
        let profile_publish = super::super::original_serve_profile::span("pool.publish_plan");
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
        super::super::original_serve_pool::window_trace::lap(
            super::super::original_serve_pool::window_trace::GPU_SPLIT,
            &mut clock,
        );
        let _p = super::super::original_serve_profile::span("pool.cpu");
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
        let p = super::super::original_serve_profile::span("adapt.choose");
        let swaps = choose_swaps(&self.state.usage, |l, e| cache.resident_slot(l, e).is_some(), self.adapt_swaps);
        drop(p);
        let p = super::super::original_serve_profile::span("adapt.queue");
        for swap in &swaps {
            let slot = self.cache.resident_slot(swap.layer, swap.outgoing).ok_or(Error::IdentityMismatch)?;
            let spans = self.source_spans(swap.layer, &[swap.incoming as u32])?.pop().ok_or(Error::IdentityMismatch)?;
            self.cache.swap_slot_queued(slot, Rc::clone(&self.bank), spans).map_err(|e| driver_error(&e))?;
        }
        drop(p);
        let p = super::super::original_serve_profile::span("adapt.arm");
        self.cache.arm_swaps().map_err(|e| driver_error(&e))?;
        drop(p);
        let _p = super::super::original_serve_profile::span("adapt.decay");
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
pub(super) fn swap_wait() -> bool {
    crate::settings::process().memory.swap_wait
}
