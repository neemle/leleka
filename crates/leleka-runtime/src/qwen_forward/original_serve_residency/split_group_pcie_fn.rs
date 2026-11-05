//! Moved out of the parent module by STRA-338: fn split_group_pcie, fn pcie_locked_only, fn adapt_tuning, fn adapt_decay, fn choose_swaps, fn choose_swaps_reference ....

#[allow(unused_imports)]
use super::*;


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

/// `LELEKA_PCIE_LOCKED_ONLY=on|1` (read once): over a pageable file-mapped bank only the experts whose pages `pin_resident` locked may
/// take the PCIe share; every other miss stays with the CPU pool. Off by default (the unrestricted split).
pub(in crate::qwen_forward) fn pcie_locked_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_PCIE_LOCKED_ONLY").is_ok_and(|v| v == "on" || v == "1"))
}

/// Experiment knobs of the adaptive tier (claude/decode-parity; the defaults are generate.cpp's constants):
/// `LELEKA_ADAPT_MIN_COUNT` (2.0: the least routed count a missing expert needs to be swapped in),
/// `LELEKA_ADAPT_MARGIN` (1.5: the count lead over the victim), `LELEKA_ADAPT_DECAY` (0.7: counts decay per adaptation).
pub(super) fn adapt_tuning() -> (f32, f32, f32) {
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

/// `LELEKA_ADAPT_DECAY` must lie in 0..=1 (upstream 4a7e373d): above 1 the usage counts grow without end (inf after a few hundred
/// adaptations) and the swap gains turn NaN, which breaks the swap sort; below 0 the counts flip sign. Anything else (out of range,
/// not a finite number) falls back to the default, with the line to log. Unset gives the default silently.
pub(super) fn adapt_decay(raw: Option<&str>) -> (f32, Option<String>) {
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
pub(super) fn choose_swaps_reference(usage: &[f32], resident: impl Fn(usize, usize) -> bool, max_swaps: usize) -> Vec<Swap> {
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
