//! The row bookkeeping of the KAR PLE cache: `Residents`, the map of cached rows with a recency queue that finds
//! the oldest rows without scanning, the hasher for dense row numbers, and the pure slot planning for a chunk
//! (`lookup_rows`, `assign_slots`) and a gather (`plan_gather`). Nothing here touches the device.

use super::{
    Entry, Error, GatherPlan, Hasher, KarPleStaged, Lookup, MAX_MISSES, PlannedMiss, Residents, Result, RowHasher,
    RowMap, UPDATE_RECORD_BYTES,
};

/// Bytes of the staging buffers for 1..=16 misses.
pub(super) fn scratch_bytes() -> usize {
    (1..=MAX_MISSES).map(|k| k * UPDATE_RECORD_BYTES).sum()
}
impl Hasher for RowHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x100000001b3);
        }
    }
    fn write_u64(&mut self, value: u64) {
        let mut x = value.wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        self.0 = x ^ (x >> 31);
    }
}
impl Residents {
    pub(super) fn len(&self) -> usize {
        self.map.len()
    }
    pub(super) fn get(&self, row: &u64) -> Option<&Entry> {
        self.map.get(row)
    }
    pub(super) fn contains_key(&self, row: &u64) -> bool {
        self.map.contains_key(row)
    }
    pub(super) fn try_reserve(
        &mut self,
        additional: usize,
    ) -> std::result::Result<(), std::collections::TryReserveError> {
        self.map.try_reserve(additional)?;
        self.order.try_reserve(additional)
    }
    /// Set the age of a held row (a no-op when it already has that age); returns its slot.
    pub(super) fn touch(&mut self, row: &u64, age: u64) -> Option<u32> {
        let entry = self.map.get_mut(row)?;
        let slot = entry.slot;
        if entry.age != age {
            entry.age = age;
            self.order.push_back((age, *row));
            self.compact_if_loose();
        }
        Some(slot)
    }
    pub(super) fn insert(&mut self, row: u64, slot: u32, age: u64) {
        self.map.insert(row, Entry { slot, age });
        self.order.push_back((age, row));
        self.compact_if_loose();
    }
    pub(super) fn remove(&mut self, row: &u64) {
        self.map.remove(row);
        while let Some(&(age, front)) = self.order.front() {
            if self.map.get(&front).is_some_and(|e| e.age == age) {
                break;
            }
            self.order.pop_front();
        }
    }
    pub(super) fn compact_if_loose(&mut self) {
        if self.order.len() > 2 * self.map.len() + 4096 {
            let map = &self.map;
            self.order.retain(|(age, row)| map.get(row).is_some_and(|e| e.age == *age));
        }
    }
    /// The `need` least recently used rows with age below `below` that `skip` does not name, oldest first, as `(row,
    /// slot)` (rows of equal age in queue order); fewer when the cache holds fewer. Also returns how many items were
    /// examined: the cost, which a test bounds. The queue answers; the full scan runs only when the queue gave fewer
    /// rows than asked.
    pub(super) fn oldest(
        &self,
        need: usize,
        below: u64,
        skip: impl Fn(u64) -> bool,
    ) -> Result<(Vec<(u64, u32)>, usize)> {
        let mut out = Vec::<(u64, u32)>::new();
        out.try_reserve_exact(need.min(self.map.len())).map_err(|_| Error::InputAllocation)?;
        let mut examined = self.oldest_from_queue(need, below, &skip, &mut out);
        if out.len() < need {
            examined += self.oldest_by_scan(need, below, &skip, &mut out)?;
        }
        #[cfg(test)]
        self.examined.fetch_add(examined, std::sync::atomic::Ordering::Relaxed);
        Ok((out, examined))
    }
    // Walk the age queue; returns how many items were examined.
    fn oldest_from_queue(
        &self,
        need: usize,
        below: u64,
        skip: &impl Fn(u64) -> bool,
        out: &mut Vec<(u64, u32)>,
    ) -> usize {
        let mut examined = 0usize;
        for &(age, row) in &self.order {
            if out.len() == need || age >= below {
                break;
            }
            examined += 1;
            if let Some(e) = self.map.get(&row)
                && e.age == age
                && !skip(row)
            {
                out.push((row, e.slot));
            }
        }
        examined
    }
    // The full scan, run only when the queue gave fewer rows than asked; returns how many items were examined.
    fn oldest_by_scan(
        &self,
        need: usize,
        below: u64,
        skip: &impl Fn(u64) -> bool,
        out: &mut Vec<(u64, u32)>,
    ) -> Result<usize> {
        let mut all: Vec<(u64, u64, u32)> = Vec::new();
        all.try_reserve_exact(self.map.len()).map_err(|_| Error::InputAllocation)?;
        all.extend(self.map.iter().filter(|(r, e)| e.age < below && !skip(**r)).map(|(r, e)| (e.age, *r, e.slot)));
        if all.len() > out.len() {
            let take = need.min(all.len());
            if take < all.len() {
                all.select_nth_unstable_by_key(take - 1, |c| (c.0, c.1));
                all.truncate(take);
            }
            all.sort_unstable_by_key(|c| (c.0, c.1));
            out.clear();
            out.extend(all.into_iter().map(|(_, r, s)| (r, s)));
        }
        Ok(self.map.len())
    }
}
impl KarPleStaged {
    pub(in super::super) fn updates(&self) -> &[u8] {
        &self.updates
    }
    pub(in super::super) fn slots(&self) -> &[u32] {
        &self.slots
    }
}
pub(super) fn lookup_rows(entries: &mut Residents, rows: &[[u64; 16]], stamp: u64) -> Result<Lookup> {
    let total = rows.len().checked_mul(16).ok_or(Error::Overflow)?;
    let mut slots = Vec::new();
    slots.try_reserve_exact(total).map_err(|_| Error::InputAllocation)?;
    let mut miss_rows = Vec::<u64>::new();
    let mut miss_of = RowMap::<u32>::default();
    let mut pending = Vec::<(u32, u32)>::new();
    for (at, row) in rows.iter().flatten().enumerate() {
        if let Some(slot) = entries.touch(row, stamp) {
            slots.push(slot);
            continue;
        }
        let miss = match miss_of.get(row) {
            Some(&m) => m,
            None => {
                let m = u32::try_from(miss_rows.len()).map_err(|_| Error::Overflow)?;
                miss_rows.push(*row);
                miss_of.insert(*row, m);
                m
            }
        };
        slots.push(u32::MAX);
        pending.push((at as u32, miss));
    }
    Ok(Lookup { slots, miss_rows, pending })
}
/// A slot for each missing row: free slots first (`next_slot..capacity`), then the least recently used rows the chunk
/// did not touch (age below `stamp`). Returns the slot and the evicted row (if any) per miss, and the new `next_slot`.
#[allow(clippy::type_complexity)]
pub(super) fn assign_slots(
    entries: &Residents,
    next_slot: u32,
    capacity: u32,
    stamp: u64,
    misses: usize,
) -> Result<(Vec<u32>, Vec<Option<u64>>, u32)> {
    let free = (capacity - next_slot) as usize;
    let from_free = free.min(misses);
    let mut miss_slot = Vec::<u32>::new();
    miss_slot.try_reserve_exact(misses).map_err(|_| Error::InputAllocation)?;
    let mut victims = Vec::<Option<u64>>::new();
    victims.try_reserve_exact(misses).map_err(|_| Error::InputAllocation)?;
    for i in 0..from_free {
        miss_slot.push(next_slot + i as u32);
        victims.push(None);
    }
    let need = misses - from_free;
    if need > 0 {
        let (oldest, _) = entries.oldest(need, stamp, |_| false)?;
        if oldest.len() < need {
            return Err(Error::InvalidDimension);
        }
        for (row, slot) in oldest {
            miss_slot.push(slot);
            victims.push(Some(row));
        }
    }
    Ok((miss_slot, victims, next_slot + from_free as u32))
}
/// The slot of each of the sixteen rows of one token: held rows keep theirs, each distinct missing row gets a free slot
/// (`next_slot..capacity`) or the slot of the least recently used row that is neither one of the sixteen nor already
/// a victim. Nothing is mutated.
pub(super) fn plan_gather(
    entries: &Residents,
    mut next_slot: u32,
    capacity: u32,
    rows: &[u64; 16],
) -> Result<GatherPlan> {
    let mut misses = Vec::<PlannedMiss>::new();
    misses.try_reserve_exact(16).map_err(|_| Error::InputAllocation)?;
    let mut selected = [0u32; 16];
    for (i, row) in rows.iter().enumerate() {
        if let Some(entry) = entries.get(row) {
            selected[i] = entry.slot;
            continue;
        }
        if let Some(miss) = misses.iter().find(|m| m.row == *row) {
            selected[i] = miss.slot;
            continue;
        }
        let (slot, victim) = place_miss(entries, &mut next_slot, capacity, (rows, &misses))?;
        selected[i] = slot;
        misses.push(PlannedMiss { at: i, row: *row, slot, victim });
    }
    Ok(GatherPlan { misses, selected, next_slot })
}
// A free slot, else the slot of the least recently used row that is neither one of the sixteen nor already a victim.
fn place_miss(
    entries: &Residents,
    next_slot: &mut u32,
    capacity: u32,
    (rows, misses): (&[u64; 16], &[PlannedMiss]),
) -> Result<(u32, Option<u64>)> {
    if *next_slot < capacity {
        let slot = *next_slot;
        *next_slot += 1;
        return Ok((slot, None));
    }
    let (oldest, _) =
        entries.oldest(1, u64::MAX, |r| rows.contains(&r) || misses.iter().any(|m| m.victim == Some(r)))?;
    let &(victim, slot) = oldest.first().ok_or(Error::InvalidDimension)?;
    Ok((slot, Some(victim)))
}
