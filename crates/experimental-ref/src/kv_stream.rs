//! KV streaming (`--kv-resident N`): the planner arithmetic of `layer.cpp` (`kv_plan`, `qsa_state_bytes`,
//! the pinned host-copy size) and the in-graph CLOCK residency resolver of `kv_stream.cu`, as a CPU oracle.
//!
//! A streamed QSA layer keeps its authoritative K/V in pinned host memory in the identity layout; VRAM holds
//! `n_slots` pages (one page = one indexer block = 4 cells) and the page table becomes a residency map:
//! `page_table[block]` = the slot holding it, `-1` = not resident, `-2` = claimed by the current resolve call.
//! `resolve` makes every block a batch of selections names resident: hits take the call's epoch and their
//! reference bit, misses are claimed once and given a victim slot by a second-chance sweep that never takes a
//! slot the call uses. [`StreamMap::resolve`] is a faithful sequential model of the kernel's three phases.
//!
//! What is *not* deterministic on the device: the order in which threads append to the miss list (phase 1).
//! The model takes it as input ([`MissOrder`]); every other effect (victim choice, hand movement, table
//! updates, counters) is a function of that order. The emulated-kernel test feeds the order the device-text run
//! actually produced.
//!
//! EXPERIMENTAL: streaming is off by default (`kv_resident == 0` keeps every cell in VRAM) and unqualified in
//! this port.

use crate::cache::PoolSet;
use crate::layout::{KvFormat, QsaShapes, StreamFormat, kv_block_bytes, kv_pool_bytes, stream_runs};

/// Threads of the resolve block: the sweep looks at `RT` consecutive slots per iteration.
pub const RT: usize = 1024;
/// `kKvCtlInts`: `[0]` epoch `[1]` hand `[2]` misses of the last call `[3]` overflow; u64 at `[4]` misses,
/// `[6]` lookups, `[8]` calls.
pub const CTL_INTS: usize = 16;
/// `qsa_kv_resident_min()`: one verify window's selections must fit at once.
pub const KV_RESIDENT_MIN: i64 = 20480;
/// `qsa_step_bytes()`: four int32.
pub const STEP_BYTES: u64 = 16;

/// `kv_stream_map_bytes`: five per-slot int arrays plus the control block.
pub const fn map_bytes(n_slots: u64) -> u64 {
    n_slots * 4 * 5 + CTL_INTS as u64 * 4
}

// ------------------------------------------------------------------------------------------ planner

/// `QsaState::kv_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamMode {
    /// Every page in VRAM, identity page table, no host copy.
    Resident = 0,
    /// Streamed: authoritative K/V in the host copy, `slots` pages in VRAM, a residency map.
    Streamed = 1,
    /// A ring (the MTP drafter's window): pages at `block % slots`, host copy for a resume.
    Ring = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPlan {
    pub mode: StreamMode,
    pub pages: i64,
    pub slots: i64,
    pub pooled_rows: i64,
}

/// `STRATA_KV_RING_OFF` / `STRATA_KV_MAIN_OFF`: A/B switches that keep a state fully resident.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanSwitches {
    pub ring_off: bool,
    pub main_off: bool,
}

/// `kv_plan` of `layer.cpp`. `ring_cells < 0` forces a fully resident state, `> 0` is the drafter's ring.
pub fn kv_plan(s: &QsaShapes, max_cells: i64, ring_cells: i64, kv_resident: i64, sw: PlanSwitches) -> KvPlan {
    let ps = s.page_size;
    let pages = (max_cells + ps - 1) / ps;
    let mut p = KvPlan { mode: StreamMode::Resident, pages, slots: pages, pooled_rows: max_cells / s.idx_block + 2 };
    if kv_resident <= 0 || ring_cells < 0 {
        return p;
    }
    if if ring_cells > 0 { sw.ring_off } else { sw.main_off } {
        return p;
    }
    if ring_cells > 0 {
        let r = (ring_cells + ps - 1) / ps;
        if r < pages {
            p.mode = StreamMode::Ring;
            p.slots = r;
            p.pooled_rows = 2; // the drafter has no indexer
        }
    } else {
        let r = (kv_resident.max(KV_RESIDENT_MIN) + ps - 1) / ps;
        if r < pages {
            p.mode = StreamMode::Streamed;
            p.slots = r;
        }
    }
    p
}

fn align16(n: u64) -> u64 {
    (n + 15) & !15
}

/// `qsa_state_bytes(g, max_cells, with_rope, ring_cells)` of one QSA layer for `format`. `ring` selects the
/// drafter's state (`ring_cells > 0`): K8V4 does not apply to it (the drafter is plain INT8), the other globals do.
pub fn qsa_state_bytes(
    s: &QsaShapes,
    format: KvFormat,
    max_cells: i64,
    with_rope: bool,
    ring_cells: i64,
    kv_resident: i64,
    sw: PlanSwitches,
) -> u64 {
    let p = kv_plan(s, max_cells, ring_cells, kv_resident, sw);
    // g_kv_hybrid && ring_cells <= 0 selects the hybrid pool; a ring state under k8v4 is INT8 (mtp.cpp)
    let pool_format = if format == KvFormat::K8V4 && ring_cells > 0 { KvFormat::Int8 } else { format };
    let mut n = kv_pool_bytes(pool_format, s, p.slots as u64) + 4 * 16;
    n += p.pages as u64 * 4; // page_table
    if p.mode == StreamMode::Streamed {
        n += map_bytes(p.slots as u64) + 6 * 16; // the residency map
    }
    n += (s.idx_block as u64 - 1) * s.idx_dim as u64 * 4; // tail
    n += s.idx_dim as u64 * 4; // dead
    n += p.pooled_rows as u64 * s.idx_dim as u64 * 4; // pooled
    n += 16; // block_pos
    if with_rope {
        n += max_cells as u64 * (s.n_rot as u64 / 2) * 4 * 2; // cos + sin tables
    }
    n += STEP_BYTES + 16; // counts and aligned attention status
    n += s.n_head as u64 * 4; // pos_dev
    align16(n) + 256
}

/// Pinned host bytes of one streamed or ring state's copy (`pages * kv_block_bytes + 4 * 256`).
pub fn host_copy_bytes(s: &QsaShapes, format: KvFormat, pages: i64) -> Option<u64> {
    let sf = StreamFormat::of(format)?;
    Some(pages as u64 * kv_block_bytes(s, sf) + 4 * 256)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// Fewer slots than the resolve block: the sweep would take one slot twice (`kv_stream_resolve` guard).
    TooFewSlots,
    /// More distinct blocks in one call than slots (the `n_q x (cap / page_size + 2)` bound).
    CallTooLarge,
    /// A block's scale run must be a multiple of 16 bytes (`kv_stream_resolve` guard).
    ScaleRunAlignment,
    /// A supplied miss order is not a permutation of the blocks the call misses.
    BadMissOrder,
    /// An id names a block outside the page table.
    BlockOutOfRange,
    /// The format cannot stream (hybrid K8V4).
    NotStreamable,
}

/// The host guards of `kv_stream_resolve`.
pub fn check_resolve(s: &QsaShapes, n_slots: i64, n_q: i64, cap: i64) -> Result<(), StreamError> {
    if s.n_head_kv * s.page_size * (s.head_dim / crate::kv_q8::KV_Q8_GROUP as i64) * 2 % 16 != 0 {
        return Err(StreamError::ScaleRunAlignment);
    }
    if n_slots < RT as i64 {
        return Err(StreamError::TooFewSlots);
    }
    // n_slots "must hold the distinct blocks of one call (n_q x (cap / page_size + 2))"
    if n_slots < n_q * (cap / s.page_size + 2) {
        return Err(StreamError::CallTooLarge);
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ the resolver

/// Order in which the device threads appended the missed blocks of phase 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MissOrder {
    /// Sequential walk: query-major, ascending id (what a single thread would append).
    Canonical,
    /// The order observed on a device (or emulated) run; must be a permutation of the missed blocks.
    Observed(Vec<i32>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveReport {
    pub epoch: i32,
    pub hand: i32,
    /// Distinct blocks that were not resident when the call began.
    pub misses: usize,
    /// Misses that received a slot (== `misses` unless the call overflowed).
    pub placed: usize,
    /// Block lookups of the call (consecutive ids of one block count once).
    pub lookups: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub misses: u64,
    pub lookups: u64,
    pub calls: u64,
    pub overflow: bool,
}

/// `KvStreamMap`: the residency state, all int32 arrays of the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamMap {
    pub page_table: Vec<i32>,
    pub slot_block: Vec<i32>,
    pub slot_stamp: Vec<i32>,
    pub slot_ref: Vec<i32>,
    pub ctl: [i32; CTL_INTS],
    pub miss_block: Vec<i32>,
    pub miss_slot: Vec<i32>,
}

impl StreamMap {
    /// `kv_stream_reset`: every block evicted, every slot free, counters zero.
    pub fn new(n_blocks: usize, n_slots: usize) -> Self {
        Self {
            page_table: vec![-1; n_blocks],
            slot_block: vec![-1; n_slots],
            slot_stamp: vec![-1; n_slots],
            slot_ref: vec![0; n_slots],
            ctl: [0; CTL_INTS],
            miss_block: vec![0; n_slots],
            miss_slot: vec![0; n_slots],
        }
    }

    pub fn n_slots(&self) -> usize {
        self.slot_block.len()
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.page_table.len(), self.n_slots());
    }

    /// `kv_stream_counters` (the u64 counters sit at ctl[4..10]).
    pub fn counters(&self) -> Counters {
        let u = |i: usize| u64::from(self.ctl[i] as u32) | (u64::from(self.ctl[i + 1] as u32) << 32);
        Counters { misses: u(4), lookups: u(6), calls: u(8), overflow: self.ctl[3] != 0 }
    }

    fn add_u64(&mut self, i: usize, v: u64) {
        let cur = u64::from(self.ctl[i] as u32) | (u64::from(self.ctl[i + 1] as u32) << 32);
        let n = cur.wrapping_add(v);
        self.ctl[i] = n as u32 as i32;
        self.ctl[i + 1] = (n >> 32) as u32 as i32;
    }

    /// One `resolve_kernel` call. `ids` is `[n_q][cap]` ascending cell ids, the width of query `q` is
    /// `steps[q * 4 + 3]`.
    pub fn resolve(
        &mut self,
        ids: &[i32],
        steps: &[i32],
        n_q: usize,
        cap: usize,
        page_size: i32,
        order: &MissOrder,
    ) -> Result<ResolveReport, StreamError> {
        let n = self.n_slots();
        if n < RT {
            return Err(StreamError::TooFewSlots);
        }
        let epoch = self.ctl[0] + 1;
        // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
        let mut lookups = 0usize;
        let mut misses: Vec<i32> = Vec::new();
        for q in 0..n_q {
            let width = steps[q * 4 + 3] as usize;
            let qi = &ids[q * cap..q * cap + cap];
            for i in 0..width {
                let b = qi[i] / page_size;
                if i > 0 && qi[i - 1] / page_size == b {
                    continue; // ids are ascending: one lookup per block
                }
                lookups += 1;
                let bu = usize::try_from(b).map_err(|_| StreamError::BlockOutOfRange)?;
                let sl = *self.page_table.get(bu).ok_or(StreamError::BlockOutOfRange)?;
                if sl >= 0 {
                    self.slot_stamp[sl as usize] = epoch;
                    self.slot_ref[sl as usize] = 1;
                } else if sl == -1 {
                    self.page_table[bu] = -2;
                    misses.push(b);
                }
            }
        }
        if misses.len() > n {
            return Err(StreamError::CallTooLarge);
        }
        if let MissOrder::Observed(o) = order {
            let mut a = o.clone();
            let mut b = misses.clone();
            a.sort_unstable();
            b.sort_unstable();
            if a != b {
                return Err(StreamError::BadMissOrder);
            }
            misses = o.clone();
        }
        for (k, b) in misses.iter().enumerate() {
            self.miss_block[k] = *b;
        }
        // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never
        //    taken; a referenced one loses its bit as the hand passes it and is taken on the next pass.
        let need = misses.len();
        let mut hand = self.ctl[1] as usize;
        let mut got = 0usize;
        let mut scanned = 0usize;
        while got < need && scanned < 3 * n {
            // the RT threads read the pre-iteration state, then write
            let mut cand = [false; RT];
            let mut mine = [false; RT];
            for t in 0..RT {
                let j = (hand + t) % n;
                mine[t] = self.slot_stamp[j] == epoch;
                cand[t] = !mine[t] && (self.slot_block[j] < 0 || self.slot_ref[j] == 0);
            }
            let want = need - got;
            let mut rank = [0usize; RT];
            let mut total = 0usize;
            for t in 0..RT {
                rank[t] = total;
                total += usize::from(cand[t]);
            }
            let mut cut = RT;
            for t in 0..RT {
                if cand[t] && rank[t] + 1 == want {
                    cut = t + 1; // the hand stops just past the last slot taken
                }
            }
            for t in 0..RT {
                let j = (hand + t) % n;
                if cand[t] && rank[t] < want {
                    self.miss_slot[got + rank[t]] = j as i32;
                    self.slot_stamp[j] = epoch; // taken: a sweep that wraps around must not take it twice
                } else if t < cut && !mine[t] {
                    self.slot_ref[j] = 0;
                }
            }
            got += total.min(want);
            hand = (hand + cut) % n;
            scanned += RT;
        }
        // 3. re-point the table; the copy kernel fills the slots
        let placed = got.min(need);
        for k in 0..need {
            let b = self.miss_block[k] as usize;
            if k >= placed {
                self.page_table[b] = -1; // overflow: never happens with a legal n_slots
                continue;
            }
            let sl = self.miss_slot[k] as usize;
            let old = self.slot_block[sl];
            if old >= 0 {
                self.page_table[old as usize] = -1;
            }
            self.slot_block[sl] = b as i32;
            self.slot_stamp[sl] = epoch;
            self.slot_ref[sl] = 1;
            self.page_table[b] = sl as i32;
        }
        self.ctl[0] = epoch;
        self.ctl[1] = hand as i32;
        self.ctl[2] = placed as i32;
        if placed < need {
            self.ctl[3] = 1;
        }
        self.add_u64(4, placed as u64);
        self.add_u64(6, lookups as u64);
        self.add_u64(8, 1);
        Ok(ResolveReport { epoch, hand: hand as i32, misses: need, placed, lookups })
    }

    /// The map inverts itself: every resident block names a slot that names it back, and every occupied slot is
    /// in the table (the invariant `kv_stream_parity.cpp` checks after every call).
    pub fn is_consistent(&self) -> bool {
        let n = self.n_slots() as i32;
        for (b, &sl) in self.page_table.iter().enumerate() {
            if sl < -1 || sl >= n || (sl >= 0 && self.slot_block[sl as usize] != b as i32) {
                return false;
            }
        }
        self.slot_block
            .iter()
            .enumerate()
            .all(|(sl, &b)| b < 0 || self.page_table.get(b as usize) == Some(&(sl as i32)))
    }

    pub fn resident_blocks(&self) -> usize {
        self.page_table.iter().filter(|s| **s >= 0).count()
    }

    /// `copy_kernel`: the first `ctl[2]` missed blocks are copied from the host copy into their slots, run by
    /// run. `slots` is the VRAM pool bundle, `host` the identity-layout copy.
    pub fn copy_missed(&self, slots: &mut PoolSet, host: &PoolSet, s: &QsaShapes, fmt: StreamFormat) {
        let need = self.ctl[2] as usize;
        for (name, len) in stream_runs(s, fmt) {
            let len = len as usize;
            let src = host.array(name).expect("host array");
            let dst = slots.array_mut(name).expect("slot array");
            for k in 0..need {
                let (b, sl) = (self.miss_block[k] as usize, self.miss_slot[k] as usize);
                dst[sl * len..(sl + 1) * len].copy_from_slice(&src[b * len..(b + 1) * len]);
            }
        }
    }
}

/// `kv_ring_table`: the static ring `block -> block % n_slots`.
pub fn ring_table(n_blocks: usize, n_slots: usize) -> Vec<i32> {
    (0..n_blocks).map(|i| (i % n_slots) as i32).collect()
}

/// `kv_ring_restore`: blocks `[b0, b1)` of the host copy into the ring slots `b % n_slots`, in runs up to the
/// ring's end (the Original issues one copy per run per array).
pub fn ring_restore(slots: &mut PoolSet, host: &PoolSet, s: &QsaShapes, fmt: StreamFormat, b0: usize, b1: usize, n_slots: usize) {
    for (name, len) in stream_runs(s, fmt) {
        let len = len as usize;
        let src = host.array(name).expect("host array");
        let dst = slots.array_mut(name).expect("slot array");
        let mut b = b0;
        while b < b1 {
            let sl = b % n_slots;
            let run = (b1 - b).min(n_slots - sl);
            dst[sl * len..(sl + run) * len].copy_from_slice(&src[b * len..(b + run) * len]);
            b += run;
        }
    }
}

/// `kv_stage_from_host`: the first `n_blocks` blocks of the host copy into an identity-layout staging pool.
pub fn stage_from_host(stage: &mut PoolSet, host: &PoolSet, s: &QsaShapes, fmt: StreamFormat, n_blocks: usize) {
    for (name, len) in stream_runs(s, fmt) {
        let len = len as usize;
        let src = host.array(name).expect("host array");
        let dst = stage.array_mut(name).expect("stage array");
        dst[..n_blocks * len].copy_from_slice(&src[..n_blocks * len]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: QsaShapes = QsaShapes::real();

    #[test]
    fn plan_matches_the_documented_modes() {
        let sw = PlanSwitches::default();
        // not streaming: all pages resident
        let p = kv_plan(&S, 262_144, 0, 0, sw);
        assert_eq!((p.mode, p.pages, p.slots, p.pooled_rows), (StreamMode::Resident, 65_536, 65_536, 65_538));
        // streaming 32768 cells of a 262144 context: 8192 slots
        let p = kv_plan(&S, 262_144, 0, 32_768, sw);
        assert_eq!((p.mode, p.slots), (StreamMode::Streamed, 8192));
        // below the minimum the minimum applies (20480 cells = 5120 slots)
        let p = kv_plan(&S, 262_144, 0, 1000, sw);
        assert_eq!((p.mode, p.slots), (StreamMode::Streamed, 5120));
        // a context that fits is not streamed
        let p = kv_plan(&S, 16_384, 0, 20_480, sw);
        assert_eq!(p.mode, StreamMode::Resident);
        // the drafter's ring
        let p = kv_plan(&S, 262_144, 256, 20_480, sw);
        assert_eq!((p.mode, p.slots, p.pooled_rows), (StreamMode::Ring, 64, 2));
        // forced fully resident
        assert_eq!(kv_plan(&S, 262_144, -1, 20_480, sw).mode, StreamMode::Resident);
        // A/B switches
        assert_eq!(kv_plan(&S, 262_144, 256, 20_480, PlanSwitches { ring_off: true, main_off: false }).mode, StreamMode::Resident);
        assert_eq!(kv_plan(&S, 262_144, 0, 20_480, PlanSwitches { ring_off: false, main_off: true }).mode, StreamMode::Resident);
    }

    #[test]
    fn resolve_guards() {
        assert_eq!(check_resolve(&S, 5120, 8, 2051), Ok(()));
        assert_eq!(check_resolve(&S, 1000, 1, 70), Err(StreamError::TooFewSlots));
        assert_eq!(check_resolve(&S, 1024, 8, 2051), Err(StreamError::CallTooLarge));
        let mut odd = S;
        odd.n_head_kv = 1;
        odd.page_size = 1; // 1 x 1 x 4 groups x 2 B = 8 B per block run
        assert_eq!(check_resolve(&odd, 5120, 1, 70), Err(StreamError::ScaleRunAlignment));
    }

    fn lcg(s: &mut u64) -> u32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 32) as u32
    }

    /// Selections shaped like the indexer's: ascending, whole 4-cell blocks.
    fn selection(seed: &mut u64, n_blocks: u32, nb: usize) -> Vec<i32> {
        let mut blocks = std::collections::BTreeSet::new();
        while blocks.len() < nb {
            blocks.insert((lcg(seed) % n_blocks) as i32);
        }
        blocks.into_iter().flat_map(|b| (0..4).map(move |i| b * 4 + i)).collect()
    }

    fn run_calls(map: &mut StreamMap, calls: usize, nb: usize, n_q: usize) {
        let cap = nb * 4;
        let mut seed = 99u64;
        for _ in 0..calls {
            let mut ids = Vec::new();
            let mut steps = Vec::new();
            for _ in 0..n_q {
                let sel = selection(&mut seed, map.page_table.len() as u32, nb);
                steps.extend_from_slice(&[0, 0, 0, sel.len() as i32]);
                ids.extend_from_slice(&sel);
            }
            let report = map.resolve(&ids, &steps, n_q, cap, 4, &MissOrder::Canonical).unwrap();
            assert_eq!(report.placed, report.misses);
            assert!(map.is_consistent());
            // every selected block is resident after the call
            for q in 0..n_q {
                for i in 0..steps[q * 4 + 3] as usize {
                    assert!(map.page_table[(ids[q * cap + i] / 4) as usize] >= 0);
                }
            }
        }
    }

    #[test]
    fn eviction_keeps_the_map_consistent_and_counters_add_up() {
        let mut map = StreamMap::new(2000, 1100);
        run_calls(&mut map, 60, 20, 3);
        let c = map.counters();
        assert!(!c.overflow);
        assert_eq!(c.calls, 60);
        assert!(c.misses > 0 && c.misses < c.lookups, "{c:?}");
        assert_eq!(map.resident_blocks(), 1100.min(map.resident_blocks()));
        assert!(map.resident_blocks() <= 1100);
        // a repeated call is all hits
        let ids: Vec<i32> = (0..40).collect();
        let steps = [0, 0, 0, 40];
        map.resolve(&ids, &steps, 1, 40, 4, &MissOrder::Canonical).unwrap();
        let before = map.counters().misses;
        let r = map.resolve(&ids, &steps, 1, 40, 4, &MissOrder::Canonical).unwrap();
        assert_eq!(r.misses, 0);
        assert_eq!(map.counters().misses, before);
    }

    #[test]
    fn a_slot_used_by_the_call_is_never_a_victim() {
        let mut map = StreamMap::new(3000, 1030);
        // fill every slot with blocks 0..1030
        for chunk in 0..(1030 / 40 + 1) {
            let first = chunk * 40;
            let ids: Vec<i32> = (first as i32 * 4..(first as i32 + 40) * 4).collect();
            let steps = [0, 0, 0, ids.len() as i32];
            map.resolve(&ids, &steps, 1, ids.len(), 4, &MissOrder::Canonical).unwrap();
        }
        assert_eq!(map.resident_blocks(), 1030);
        // one call that hits 40 resident blocks and misses 40 new ones: no hit block may be evicted
        let mut ids: Vec<i32> = (100..140).flat_map(|b| (0..4).map(move |i| b * 4 + i)).collect();
        ids.extend((2000..2040).flat_map(|b| (0..4).map(move |i| b * 4 + i)));
        let steps = [0, 0, 0, ids.len() as i32];
        map.resolve(&ids, &steps, 1, ids.len(), 4, &MissOrder::Canonical).unwrap();
        for b in 100..140 {
            assert!(map.page_table[b] >= 0, "hit block {b} was evicted");
        }
        for b in 2000..2040 {
            assert!(map.page_table[b] >= 0);
        }
    }

    #[test]
    fn observed_miss_order_changes_only_the_pairing_not_the_victim_set() {
        let ids: Vec<i32> = [7, 3, 500, 9].iter().flat_map(|b: &i32| (0..4).map(move |i| b * 4 + i)).collect();
        // ids must be ascending for the dedupe; resolve a sorted selection
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        let steps = [0, 0, 0, sorted.len() as i32];
        let mut a = StreamMap::new(600, 1030);
        let mut b = a.clone();
        a.resolve(&sorted, &steps, 1, sorted.len(), 4, &MissOrder::Canonical).unwrap();
        b.resolve(&sorted, &steps, 1, sorted.len(), 4, &MissOrder::Observed(vec![500, 9, 3, 7])).unwrap();
        let mut sa = a.miss_slot[..4].to_vec();
        let mut sb = b.miss_slot[..4].to_vec();
        sa.sort_unstable();
        sb.sort_unstable();
        assert_eq!(sa, sb);
        assert_ne!(a.page_table, b.page_table);
        assert!(a.is_consistent() && b.is_consistent());
        assert_eq!(
            a.resolve(&sorted, &steps, 1, sorted.len(), 4, &MissOrder::Observed(vec![1, 2, 3, 4])),
            Err(StreamError::BadMissOrder)
        );
    }

    #[test]
    fn too_many_distinct_blocks_for_the_slots_is_refused() {
        let mut map = StreamMap::new(5000, 1024);
        let ids: Vec<i32> = (0..1025 * 4).collect();
        let steps = [0, 0, 0, ids.len() as i32];
        assert_eq!(
            map.resolve(&ids, &steps, 1, ids.len(), 4, &MissOrder::Canonical),
            Err(StreamError::CallTooLarge)
        );
    }

    #[test]
    fn ring_table_and_restore() {
        let t = ring_table(10, 4);
        assert_eq!(t, [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]);
        let rows = 10 * S.rows_per_page();
        let mut host = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
        for (i, b) in host.k_q.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        for (i, b) in host.k_scale.iter_mut().enumerate() {
            *b = (i % 13) as u8;
        }
        let mut ring = PoolSet::new(KvFormat::Int8, &S, 4 * S.rows_per_page()).unwrap();
        ring_restore(&mut ring, &host, &S, StreamFormat::Int8, 6, 10, 4);
        let len = 2048; // k_q bytes of a block
        for b in 6..10 {
            let sl = b % 4;
            assert_eq!(ring.k_q[sl * len..(sl + 1) * len], host.k_q[b * len..(b + 1) * len]);
        }
    }

    #[test]
    fn state_bytes_grow_with_resident_slots_only() {
        let sw = PlanSwitches::default();
        let full = qsa_state_bytes(&S, KvFormat::Int8, 262_144, true, 0, 0, sw);
        let streamed = qsa_state_bytes(&S, KvFormat::Int8, 262_144, true, 0, 20_480, sw);
        assert!(streamed < full);
        // the streamed state is the resident one minus the evicted pages' KV, plus the map
        let removed = kv_pool_bytes(KvFormat::Int8, &S, 65_536) - kv_pool_bytes(KvFormat::Int8, &S, 5120);
        assert_eq!(full - streamed, removed - map_bytes(5120) - 6 * 16);
        assert_eq!(host_copy_bytes(&S, KvFormat::Int8, 65_536), Some(65_536 * 4224 + 1024));
        assert_eq!(host_copy_bytes(&S, KvFormat::K8V4, 10), None);
    }
}
