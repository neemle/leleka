//! Small stateful helpers of the VRAM expert tier: the span cache of bank spans per (layer, expert), the PCIe share
//! controllers (`PcieLag` from copy lateness, `PcieAuto`) and ResidencyState (usage counts, round marks).

use super::{
    ExpertTierConfig, GpuExpertPool, PcieAuto, PcieLag, ResidencyState, ResidencyStats, ResidentExpertBankSpan, Result,
    SpanCache, SwapSources, source_spans,
};
use crate::model_binding::weight_binding::RoutedShape;
use crate::settings::MemorySettings;

impl std::fmt::Debug for SpanCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpanCache({} sets)", self.sets.len())
    }
}
impl SpanCache {
    /// A key unique over every kernel set's model: the stride is the widest model's expert count.
    pub(super) fn key(layer: usize, expert: u32) -> u32 {
        layer as u32 * leleka_cuda_driver::MAX_EXPERTS + expert
    }
    pub(super) fn get(&self, layer: usize, expert: u32) -> Option<[ResidentExpertBankSpan; 3]> {
        self.sets.get(&Self::key(layer, expert)).cloned()
    }
    pub(super) fn contains(&self, layer: usize, expert: u32) -> bool {
        self.sets.contains_key(&Self::key(layer, expert))
    }
    pub(super) fn insert(&mut self, layer: usize, expert: u32, spans: [ResidentExpertBankSpan; 3]) {
        self.sets.insert(Self::key(layer, expert), spans);
    }
}
impl PcieLag {
    pub(super) const MIN: u32 = 32;
    pub(super) const MAX: u32 = 176;
    pub(super) const WAIT: std::time::Duration = std::time::Duration::from_millis(3);
    pub(crate) fn from_settings(start_num: u32, memory: &MemorySettings) -> Option<Self> {
        if !memory.pcie_auto_lag || start_num == 0 {
            return None;
        }
        Some(Self {
            num: start_num.clamp(Self::MIN, Self::MAX),
            lag_us: 0.0,
            groups: 0,
            ema_us: None,
            rounds_since_up: 0,
        })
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
impl PcieAuto {
    pub(super) const TRIAL: u32 = 6;
    pub(super) const EXPLORE_EVERY: u32 = 30;
    pub(crate) fn from_settings(start_num: u32, memory: &MemorySettings) -> Option<Self> {
        if !memory.pcie_auto_on || start_num == 0 {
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
            self.settle_trial();
        } else if self.since_explore >= Self::EXPLORE_EVERY {
            self.explore();
        }
    }
    fn settle_trial(&mut self) {
        if self.left == 0 {
            // the trial ended: keep the cheaper of the two
            let (a, b) = (self.ema[self.trying].unwrap_or(f64::MAX), self.ema[self.incumbent].unwrap_or(f64::MAX));
            if a < b {
                self.incumbent = self.trying;
            }
            self.trying = self.incumbent;
            self.left = 0;
        }
    }
    fn explore(&mut self) {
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
impl ResidencyState {
    pub(crate) fn new(config: &ExpertTierConfig, memory: &MemorySettings, shape: RoutedShape) -> Self {
        let routing =
            memory.dump_routing.as_ref().and_then(|path| std::fs::File::create(path).ok()).map(std::io::BufWriter::new);
        Self {
            shape,
            usage: if config.adaptive() { vec![0.0; shape.table_len()] } else { Vec::new() },
            stats: ResidencyStats::default(),
            routing,
            pcie_auto: None,
            pcie_lag: None,
            strata_pcie_link_gbps: config.strata_pcie_auto,
            strata_pcie_auto: None,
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
        self.marks
            .iter()
            .map(|m| [m[0] - self.mark_base[0], m[1] - self.mark_base[1], m[2] - self.mark_base[2]])
            .collect()
    }
    /// The adaptive tier's routed counts (`layer * experts + expert`; empty when the tier is off).
    pub(crate) fn usage(&self) -> &[f32] {
        &self.usage
    }
    /// A fresh adaptive history: the routed counts start empty (the experiments' first-request state).
    pub(crate) fn clear_usage(&mut self) {
        self.usage.iter_mut().for_each(|v| *v = 0.0);
    }
    /// Add `scale * counts` (`layer * experts + expert`) to the adaptive tier's routed counts (no-op when it is off).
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
    pub(super) fn record_routing(&mut self, layer: usize, ids: &[i32], weights: &[f32]) {
        let Some(routing) = self.routing.as_mut() else { return };
        if ids.len() != weights.len() {
            return;
        }
        let top_k = self.shape.selected;
        let mut record = Vec::with_capacity(8 + 8 * top_k);
        for (row, w) in ids.chunks_exact(top_k).zip(weights.chunks_exact(top_k)) {
            record.clear();
            record.extend_from_slice(&(layer as i32).to_le_bytes());
            record.extend_from_slice(&(top_k as i32).to_le_bytes());
            row.iter().for_each(|e| record.extend_from_slice(&e.to_le_bytes()));
            w.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes()));
            let _ = std::io::Write::write_all(routing, &record);
        }
    }
}
impl GpuExpertPool<'_, '_, '_> {
    pub(super) fn source_spans(&mut self, layer: usize, experts: &[u32]) -> Result<Vec<[ResidentExpertBankSpan; 3]>> {
        let mut sources =
            SwapSources { binding: self.binding, moe: self.moe, cpu: &mut *self.cpu, known: &mut self.state.spans };
        source_spans(&mut sources, &self.bank, layer, experts)
    }
}
