//! The KV residency map (StreamMap): CPU model of the CLOCK resolver that claims slots for missed blocks, plus the
//! ring table, the ring restore and the staging copy from the host pool.

use super::{
    CTL_INTS, Counters, MissOrder, PoolSet, QsaShapes, RT, ResolveBatch, ResolveReport, RingSpan, StreamError,
    StreamFormat, StreamMap, stream_runs,
};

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

    pub(super) fn add_u64(&mut self, i: usize, v: u64) {
        let cur = u64::from(self.ctl[i] as u32) | (u64::from(self.ctl[i + 1] as u32) << 32);
        let n = cur.wrapping_add(v);
        self.ctl[i] = n as u32 as i32;
        self.ctl[i + 1] = (n >> 32) as u32 as i32;
    }

    /// One `resolve_kernel` call over the selections of `batch`.
    pub fn resolve(&mut self, batch: ResolveBatch, order: &MissOrder) -> Result<ResolveReport, StreamError> {
        let n = self.n_slots();
        if n < RT {
            return Err(StreamError::TooFewSlots);
        }
        let epoch = self.ctl[0] + 1;
        let (lookups, misses) = self.claim_misses(&batch, epoch)?;
        if misses.len() > n {
            return Err(StreamError::CallTooLarge);
        }
        let misses = observed_order(misses, order)?;
        for (k, b) in misses.iter().enumerate() {
            self.miss_block[k] = *b;
        }
        let need = misses.len();
        let (hand, got) = self.sweep_victims(need, epoch);
        let placed = got.min(need);
        self.place_misses(need, placed, epoch);
        self.record_call(epoch, hand, (placed, need), lookups);
        Ok(ResolveReport { epoch, hand: hand as i32, misses: need, placed, lookups })
    }

    /// Store the call's epoch, hand and placement count (the overflow flag when not every miss found a slot)
    /// and add to the lookup, miss and call counters.
    fn record_call(&mut self, epoch: i32, hand: usize, (placed, need): (usize, usize), lookups: usize) {
        self.ctl[0] = epoch;
        self.ctl[1] = hand as i32;
        self.ctl[2] = placed as i32;
        if placed < need {
            self.ctl[3] = 1;
        }
        self.add_u64(4, placed as u64);
        self.add_u64(6, lookups as u64);
        self.add_u64(8, 1);
    }

    /// Step 1: hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2).
    /// Returns the number of lookups and the claimed blocks in lookup order.
    fn claim_misses(&mut self, batch: &ResolveBatch, epoch: i32) -> Result<(usize, Vec<i32>), StreamError> {
        let ResolveBatch { ids, steps, query_count: n_q, capacity: cap, page_size } = *batch;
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
                if self.look_up(b, epoch)? {
                    misses.push(b);
                }
            }
        }
        Ok((lookups, misses))
    }

    /// One block lookup: a resident block takes the epoch and its reference bit; a missing one is claimed (true).
    fn look_up(&mut self, b: i32, epoch: i32) -> Result<bool, StreamError> {
        let bu = usize::try_from(b).map_err(|_| StreamError::BlockOutOfRange)?;
        let sl = *self.page_table.get(bu).ok_or(StreamError::BlockOutOfRange)?;
        if sl >= 0 {
            self.slot_stamp[sl as usize] = epoch;
            self.slot_ref[sl as usize] = 1;
        } else if sl == -1 {
            self.page_table[bu] = -2;
            return Ok(true);
        }
        Ok(false)
    }

    /// Step 2: one victim per miss, a clock sweep from the hand. A slot this call uses (stamp == epoch) is never
    /// taken; a referenced one loses its bit as the hand passes it and is taken on the next pass.
    /// Returns the final hand and how many victims were found.
    fn sweep_victims(&mut self, need: usize, epoch: i32) -> (usize, usize) {
        let n = self.n_slots();
        let mut hand = self.ctl[1] as usize;
        let mut got = 0usize;
        let mut scanned = 0usize;
        while got < need && scanned < 3 * n {
            let (taken, cut) = self.sweep_window(hand, (need - got, got), epoch);
            got += taken;
            hand = (hand + cut) % n;
            scanned += RT;
        }
        (hand, got)
    }

    /// One window of RT slots at `hand`: the threads read the pre-iteration state, then write. Returns how many
    /// victims were taken and how far the hand advances.
    fn sweep_window(&mut self, hand: usize, (want, got): (usize, usize), epoch: i32) -> (usize, usize) {
        let n = self.n_slots();
        let mut cand = [false; RT];
        let mut mine = [false; RT];
        for t in 0..RT {
            let j = (hand + t) % n;
            mine[t] = self.slot_stamp[j] == epoch;
            cand[t] = !mine[t] && (self.slot_block[j] < 0 || self.slot_ref[j] == 0);
        }
        let (rank, total) = candidate_ranks(&cand);
        let cut = stop_after(&cand, &rank, want);
        for t in 0..RT {
            let j = (hand + t) % n;
            if cand[t] && rank[t] < want {
                self.miss_slot[got + rank[t]] = j as i32;
                self.slot_stamp[j] = epoch; // taken: a sweep that wraps around must not take it twice
            } else if t < cut && !mine[t] {
                self.slot_ref[j] = 0;
            }
        }
        (total.min(want), cut)
    }

    /// Step 3: re-point the table; the copy kernel fills the slots.
    fn place_misses(&mut self, need: usize, placed: usize, epoch: i32) {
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
pub fn ring_restore(slots: &mut PoolSet, host: &PoolSet, s: &QsaShapes, fmt: StreamFormat, span: RingSpan) {
    let RingSpan { first_block: b0, end_block: b1, slot_count: n_slots } = span;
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

/// The misses in the order the caller observed them, which must be a permutation of the claimed ones.
fn observed_order(misses: Vec<i32>, order: &MissOrder) -> Result<Vec<i32>, StreamError> {
    let MissOrder::Observed(o) = order else {
        return Ok(misses);
    };
    let mut a = o.clone();
    let mut b = misses;
    a.sort_unstable();
    b.sort_unstable();
    if a != b {
        return Err(StreamError::BadMissOrder);
    }
    Ok(o.clone())
}

/// Each candidate's rank among the candidates before it, and their number.
fn candidate_ranks(cand: &[bool; RT]) -> ([usize; RT], usize) {
    let mut rank = [0usize; RT];
    let mut total = 0usize;
    for t in 0..RT {
        rank[t] = total;
        total += usize::from(cand[t]);
    }
    (rank, total)
}

/// How far the hand advances: just past the last slot taken, or the whole window.
fn stop_after(cand: &[bool; RT], rank: &[usize; RT], want: usize) -> usize {
    let mut cut = RT;
    for t in 0..RT {
        if cand[t] && rank[t] + 1 == want {
            cut = t + 1;
        }
    }
    cut
}
