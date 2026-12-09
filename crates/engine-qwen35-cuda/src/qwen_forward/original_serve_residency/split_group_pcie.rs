//! The window split of one expert group: distinct experts in routing order become VRAM groups, the last eligible
//! misses up to the PCIe share go over PCIe, the rest stay with the CPU, with the route tail skip applied first.
//! Pure planning over ids and residency; it touches no device and no source.

use super::{
    AdaptTuning, Error, GroupSplit, MAX_WINDOW_ENTRIES, ORIGINAL_VERIFY_MAX_PCIE_FETCHES, OriginalVerifyGpuPlan,
    ResidencyStats, Result, Swap, SwapCap, TieOrder,
};
use crate::model_binding::weight_binding::RoutedShape;

/// `split_group_tail` with a say in which misses may take the PCIe share: only an expert `pcie_ok` accepts is staged,
/// the share
/// is still `nmiss * pcie_num >> 8` of ALL the misses but capped by the number that are eligible, and it is the last
/// eligible
/// misses in routing order. `|_| true` is the unrestricted split. The pageable file-mapped bank uses it to keep PCIe
/// to experts
/// whose pages are page-locked (`LELEKA_PCIE_LOCKED_ONLY`): a copy out of pageable pages is staged by the driver on
/// the calling
/// thread, which is the thread that drives the whole window.
pub(in crate::qwen_forward) fn split_group_pcie(
    group: RoutedGroup<'_>,
    resident: impl Fn(u32) -> Option<usize>,
    policy: PcieSplitPolicy,
    pcie_ok: impl Fn(u32) -> bool,
) -> Result<GroupSplit> {
    let RoutedGroup { ids, k, cap, experts } = group;
    let PcieSplitPolicy { pcie_num, staging, tail_rank } = policy;
    let n = ids.len();
    if k == 0 || n == 0 || n % k != 0 || n > MAX_WINDOW_ENTRIES || n > cap || pcie_num > 256 {
        return Err(Error::InvalidDimension);
    }
    // an id outside the model's experts is no expert at all: it is the CPU's (kind -1) whatever its value
    let checked: Vec<i32> = ids.iter().map(|&e| if (0..experts as i32).contains(&e) { e } else { -1 }).collect();
    let ids = &checked[..];
    let mut firsts = group_firsts(ids, &resident);
    let (skip, skipped_experts) = tail_skip(ids, (k, tail_rank), &mut firsts, &resident);
    let m = if pcie_num > 0 { (firsts.nmiss * pcie_num as usize) >> 8 } else { 0 };
    // the misses that may be staged (all of them unless the caller restricts the share)
    let eligible = eligible_misses(ids, &firsts.distinct, &skip, (&resident, &pcie_ok));
    let share = PcieShare { eligible, m: m.min(eligible), staging, rank: 0 };
    let (kinds, plan, pcie_experts) = assign_kinds(ids, (&firsts, &skip), (&resident, &pcie_ok), share);
    Ok(GroupSplit { plan, kinds, pcie_experts, skipped_experts })
}

/// The routed ids of one expert group and the shape they are split under: `k` experts per row among `experts`, `cap`
/// the window's plan capacity (`max_t * k`).
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct RoutedGroup<'a> {
    pub(in crate::qwen_forward) ids: &'a [i32],
    pub(in crate::qwen_forward) k: usize,
    pub(in crate::qwen_forward) cap: usize,
    pub(in crate::qwen_forward) experts: usize,
}
impl<'a> RoutedGroup<'a> {
    /// A group of `ids` routed by a model of this shape (its experts per row) under plan capacity `cap`.
    pub(in crate::qwen_forward) fn new(ids: &'a [i32], shape: RoutedShape, cap: usize) -> Self {
        Self { ids, k: shape.selected, cap, experts: shape.experts }
    }
}

/// How a group's misses are shared out: the PCIe share in 256ths (`pcie_num`, 0: no PCIe), the group's staging blobs
/// and the route tail skip rank (`tail_rank`, 0: no skip).
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PcieSplitPolicy {
    pub(in crate::qwen_forward) pcie_num: u32,
    pub(in crate::qwen_forward) staging: usize,
    pub(in crate::qwen_forward) tail_rank: u32,
}

/// First-use bookkeeping of a group's ids: the first entry with the same id, the distinct first entries in routing
/// order, and how many distinct experts miss the VRAM tier.
struct Firsts {
    first_of: Vec<usize>,
    distinct: Vec<usize>,
    nmiss: usize,
}
/// An id the split admitted (`split_group_pcie` turns every id outside the model's experts into -1).
fn is_valid_expert(e: i32) -> bool {
    e >= 0
}
fn is_miss(e: i32, resident: &impl Fn(u32) -> Option<usize>) -> bool {
    is_valid_expert(e) && resident(e as u32).is_none()
}
fn group_firsts(ids: &[i32], resident: &impl Fn(u32) -> Option<usize>) -> Firsts {
    let n = ids.len();
    // first_of[i]: the first entry with the same id; distinct: the first entries in routing order
    let mut first_of = vec![0usize; n];
    let mut distinct = Vec::with_capacity(n);
    let mut nmiss = 0usize;
    for i in 0..n {
        first_of[i] = (0..i).find(|&j| ids[j] == ids[i]).map_or(i, |j| first_of[j]);
        if first_of[i] == i {
            distinct.push(i);
            if is_miss(ids[i], resident) {
                nmiss += 1;
            }
        }
    }
    Firsts { first_of, distinct, nmiss }
}
/// The route tail skip: a missed expert no token of the window routes above rank `tail_rank` is dropped.
fn tail_skip(
    ids: &[i32],
    (k, tail_rank): (usize, u32),
    firsts: &mut Firsts,
    resident: &impl Fn(u32) -> Option<usize>,
) -> (Vec<bool>, usize) {
    let n = ids.len();
    let mut skip = vec![false; n];
    let mut skipped_experts = 0usize;
    if tail_rank > 0 {
        let mut best = vec![usize::MAX; n];
        for i in 0..n {
            best[firsts.first_of[i]] = best[firsts.first_of[i]].min(i % k);
        }
        for &i0 in &firsts.distinct {
            if is_miss(ids[i0], resident) && best[i0] >= tail_rank as usize {
                skip[i0] = true;
                skipped_experts += 1;
                firsts.nmiss -= 1;
            }
        }
    }
    (skip, skipped_experts)
}
fn eligible_misses(
    ids: &[i32],
    distinct: &[usize],
    skip: &[bool],
    (resident, pcie_ok): (&impl Fn(u32) -> Option<usize>, &impl Fn(u32) -> bool),
) -> usize {
    distinct.iter().filter(|&&i0| !skip[i0] && is_miss(ids[i0], resident) && pcie_ok(ids[i0] as u32)).count()
}
/// The PCIe share of a group: the last `m` of the `eligible` misses in routing order, within the staging blobs.
struct PcieShare {
    eligible: usize,
    m: usize,
    staging: usize,
    rank: usize,
}
impl PcieShare {
    /// Whether the next eligible miss takes the PCIe share, with `staged` groups staged so far.
    fn takes(&mut self, staged: usize) -> bool {
        let take =
            self.rank >= self.eligible - self.m && staged < self.staging && staged < ORIGINAL_VERIFY_MAX_PCIE_FETCHES;
        self.rank += 1;
        take
    }
}
/// `(kind, vram slot)` of one distinct expert: -2 skipped, 0 VRAM, 1 PCIe, -1 CPU.
fn expert_kind(
    e: i32,
    skipped: bool,
    (resident, pcie_ok): (&impl Fn(u32) -> Option<usize>, &impl Fn(u32) -> bool),
    (share, staged): (&mut PcieShare, usize),
) -> (i8, Option<usize>) {
    if skipped {
        return (-2, None);
    }
    if !is_valid_expert(e) {
        return (-1, None);
    }
    match resident(e as u32) {
        Some(s) => (0, Some(s)),
        None if pcie_ok(e as u32) => (if share.takes(staged) { 1 } else { -1 }, None),
        None => (-1, None),
    }
}
fn mark_members(kinds: &mut [i8], members: &[u16], kind: i8) {
    for &i in members {
        kinds[usize::from(i)] = kind;
    }
}
fn assign_kinds(
    ids: &[i32],
    (firsts, skip): (&Firsts, &[bool]),
    (resident, pcie_ok): (&impl Fn(u32) -> Option<usize>, &impl Fn(u32) -> bool),
    mut share: PcieShare,
) -> (Vec<i8>, OriginalVerifyGpuPlan, Vec<u32>) {
    let n = ids.len();
    let mut kinds = vec![-1i8; n];
    let mut plan = OriginalVerifyGpuPlan::new();
    let mut pcie_groups: Vec<Vec<u16>> = Vec::new();
    let mut pcie_experts = Vec::new();
    for &i0 in &firsts.distinct {
        let e = ids[i0];
        let (kind, slot) = expert_kind(e, skip[i0], (resident, pcie_ok), (&mut share, pcie_groups.len()));
        let members: Vec<u16> = (i0..n).filter(|&i| firsts.first_of[i] == i0).map(|i| i as u16).collect();
        mark_members(&mut kinds, &members, kind);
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
    (kinds, plan, pcie_experts)
}

/// `LELEKA_PCIE_LOCKED_ONLY=on|1` (read once): over a pageable file-mapped bank only the experts whose pages
/// `pin_resident` locked may
/// take the PCIe share; every other miss stays with the CPU pool. Off by default (the unrestricted split).

/// generate.cpp `adapt`'s ranking over `usage[l * experts + e]` (`shape` the model's): per layer the non-resident
/// experts routed at least twice (most first) against the resident ones (least first), pairwise while
/// `cand >= vict + 1.5`; all layers' swaps by gain, the best `max_swaps`. Ties keep ascending expert / layer
/// order (`std::sort` leaves tie order unspecified).
pub(in crate::qwen_forward) fn choose_swaps(
    shape: RoutedShape,
    usage: &[f32],
    resident: impl Fn(usize, usize) -> bool,
    max_swaps: usize,
    tuning: AdaptTuning,
) -> Vec<Swap> {
    choose_swaps_by(shape, usage, resident, SwapCap { max_swaps, ties: TieOrder::LowLayerFirst, tuning })
}
/// `choose_swaps` with the order in which equal-gain swaps compete for the `max_swaps` cap (`cap.ties`).
pub(in crate::qwen_forward) fn choose_swaps_by(
    shape: RoutedShape,
    usage: &[f32],
    resident: impl Fn(usize, usize) -> bool,
    cap: SwapCap,
) -> Vec<Swap> {
    let SwapCap { max_swaps, ties, tuning: AdaptTuning { min_count, margin, .. } } = cap;
    let RoutedShape { layers, experts, .. } = shape;
    let mut swaps = Vec::new();
    if usage.len() != shape.table_len() {
        return swaps;
    }
    let mut cand: Vec<(f32, usize)> = Vec::with_capacity(experts);
    let mut vict: Vec<(f32, usize)> = Vec::with_capacity(experts);
    for layer in 0..layers {
        cand.clear();
        vict.clear();
        let u = &usage[layer * experts..(layer + 1) * experts];
        partition_layer(u, layer, &resident, min_count, (&mut cand, &mut vict));
        if cand.is_empty() || vict.is_empty() {
            continue;
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        trim_victims(&mut vict, cand.len());
        push_pairs(&cand, &vict, margin, layer, &mut swaps);
    }
    ties.order(&mut swaps, layers);
    swaps.truncate(max_swaps);
    swaps
}
/// One layer's experts split into swap candidates (not resident, routed often enough) and victims (resident).
fn partition_layer(
    u: &[f32],
    layer: usize,
    resident: &impl Fn(usize, usize) -> bool,
    min_count: f32,
    (cand, vict): (&mut Vec<(f32, usize)>, &mut Vec<(f32, usize)>),
) {
    for (e, &value) in u.iter().enumerate() {
        if !resident(layer, e) {
            if value >= min_count {
                cand.push((value, e));
            }
        } else {
            vict.push((value, e));
        }
    }
}
/// Only as many victims as there are candidates can pair. The stable sort by value of experts pushed in ascending
/// order is the order by (value, expert): selecting the `m` least of that total order and sorting only those gives
/// the same first `m` without sorting all residents.
fn trim_victims(vict: &mut Vec<(f32, usize)>, candidates: usize) {
    let m = candidates.min(vict.len());
    let by_value_then_expert = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    if m < vict.len() {
        vict.select_nth_unstable_by(m - 1, by_value_then_expert);
        vict.truncate(m);
    }
    vict.sort_by(by_value_then_expert);
}
/// The swaps of one layer: candidates (most routed first) against victims (least routed first) while the lead holds.
fn push_pairs(cand: &[(f32, usize)], vict: &[(f32, usize)], margin: f32, layer: usize, swaps: &mut Vec<Swap>) {
    for (c, v) in cand.iter().zip(vict) {
        if c.0 < v.0 + margin {
            break;
        }
        swaps.push(Swap { gain: c.0 - v.0, layer, incoming: c.1, outgoing: v.1 });
    }
}

/// The earlier implementation (full sorts), kept to prove the faster one picks exactly the same swaps in the same
/// order.
#[cfg(test)]
pub(super) fn choose_swaps_reference(
    shape: RoutedShape,
    usage: &[f32],
    resident: impl Fn(usize, usize) -> bool,
    max_swaps: usize,
    tuning: AdaptTuning,
) -> Vec<Swap> {
    let AdaptTuning { min_count, margin, .. } = tuning;
    let RoutedShape { layers, experts, .. } = shape;
    let mut swaps = Vec::new();
    if usage.len() != shape.table_len() {
        return swaps;
    }
    for layer in 0..layers {
        let u = &usage[layer * experts..(layer + 1) * experts];
        let mut cand: Vec<(f32, usize)> = Vec::new();
        let mut vict: Vec<(f32, usize)> = Vec::new();
        partition_layer(u, layer, &resident, min_count, (&mut cand, &mut vict));
        if cand.is_empty() || vict.is_empty() {
            continue;
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        vict.sort_by(|a, b| a.0.total_cmp(&b.0));
        push_pairs(&cand, &vict, margin, layer, &mut swaps);
    }
    swaps.sort_by(|a, b| b.gain.total_cmp(&a.gain));
    swaps.truncate(max_swaps);
    swaps
}
impl ResidencyStats {
    pub(crate) fn describe(&self) -> String {
        let all = (self.vram_entries + self.pcie_entries + self.cpu_entries).max(1) as f64;
        let tail = if self.tail_entries > 0 {
            format!(", route tail skip {} entries / {} experts", self.tail_entries, self.tail_experts)
        } else {
            String::new()
        };
        format!(
            "expert tier: {} layer groups, entries vram {} ({:.1}%) pcie {} ({:.1}%) cpu {} ({:.1}%), \
             {} adaptations, {} swaps{}",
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
