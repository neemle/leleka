//! Bounded exact per-matrix LRU metadata. No weight or device capability lives here.
use super::{Error, MoeWeightDescriptor, Result};

pub(super) const MAX_KEYS: usize = 48 * (512 * 3 + 4);
const PER_LAYER: usize = 512 * 3 + 4;
const ABSENT: usize = usize::MAX;
const MAX_PROTECTED: usize = 4;
#[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
const HOST_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Node {
    key: MoeWeightDescriptor,
    age: u64,
}
pub(super) struct LruIndex {
    heap: Vec<Node>,
    positions: Vec<usize>,
    limit: usize,
    last_age: u64,
}
/// Private, non-cloneable metadata preflight. Stable positions storage binds it
/// to this index; any intervening update/removal invalidates age/length binding.
pub(super) struct PreparedUpdates {
    owner: usize,
    old_len: usize,
    old_age: u64,
    nodes: [Option<Node>; 3],
    len: usize,
}
fn slot(key: MoeWeightDescriptor) -> Result<usize> {
    let layer = usize::try_from(key.layer).map_err(|_| Error::Overflow)?;
    if layer >= MAX_KEYS / PER_LAYER {
        return Err(Error::InvalidDimension);
    }
    let within = match key.expert {
        Some(expert) if expert < 512 && key.role < 3 => expert as usize * 3 + key.role as usize,
        None if key.role < 4 => 512 * 3 + key.role as usize,
        _ => return Err(Error::InvalidDimension),
    };
    Ok(layer * PER_LAYER + within)
}
impl LruIndex {
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn new() -> Result<Self> {
        Self::with_capacity(MAX_KEYS)
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn with_capacity(limit: usize) -> Result<Self> {
        if limit == 0 || limit > MAX_KEYS {
            return Err(Error::InvalidDimension);
        }
        let requested = limit
            .checked_mul(std::mem::size_of::<Node>())
            .and_then(|n| n.checked_add(MAX_KEYS.checked_mul(std::mem::size_of::<usize>())?))
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::Overflow)?;
        if requested > HOST_LIMIT {
            return Err(Error::InputAllocation);
        }
        let mut heap = Vec::new();
        heap.try_reserve_exact(limit)
            .map_err(|_| Error::InputAllocation)?;
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(MAX_KEYS)
            .map_err(|_| Error::InputAllocation)?;
        positions.resize(MAX_KEYS, ABSENT);
        let index = Self {
            heap,
            positions,
            limit,
            last_age: 0,
        };
        if index.metadata_bytes()? > HOST_LIMIT {
            return Err(Error::InputAllocation);
        }
        Ok(index)
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn metadata_bytes(&self) -> Result<usize> {
        self.heap
            .capacity()
            .checked_mul(std::mem::size_of::<Node>())
            .and_then(|n| {
                n.checked_add(
                    self.positions
                        .capacity()
                        .checked_mul(std::mem::size_of::<usize>())?,
                )
            })
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::Overflow)
    }
    pub(super) fn len(&self) -> usize {
        self.heap.len()
    }
    fn position(&self, key: MoeWeightDescriptor) -> Result<Option<usize>> {
        let index = self.positions[slot(key)?];
        if index == ABSENT {
            return Ok(None);
        }
        if self.heap.get(index).is_none_or(|node| node.key != key) {
            return Err(Error::IdentityMismatch);
        }
        Ok(Some(index))
    }
    pub(super) fn entry_age(&self, key: MoeWeightDescriptor) -> Result<Option<u64>> {
        self.position(key)
            .map(|position| position.map(|p| self.heap[p].age))
    }
    pub(super) fn prepare_updates(
        &self,
        updates: &[(MoeWeightDescriptor, u64)],
    ) -> Result<PreparedUpdates> {
        if updates.is_empty() || updates.len() > 3 {
            return Err(Error::InvalidDimension);
        }
        let mut nodes = [None; 3];
        let mut additional = 0usize;
        let mut age = self.last_age;
        for (index, &(key, next_age)) in updates.iter().enumerate() {
            if next_age <= age {
                return Err(Error::Overflow);
            }
            age = next_age;
            let key_slot = slot(key)?;
            for &(prior, _) in &updates[..index] {
                if slot(prior)? == key_slot {
                    return Err(Error::IdentityMismatch);
                }
            }
            if self.position(key)?.is_none() {
                additional += 1;
            }
            nodes[index] = Some(Node { key, age: next_age });
        }
        if self
            .heap
            .len()
            .checked_add(additional)
            .ok_or(Error::Overflow)?
            > self.limit
        {
            return Err(Error::InputAllocation);
        }
        Ok(PreparedUpdates {
            owner: self.positions.as_ptr() as usize,
            old_len: self.heap.len(),
            old_age: self.last_age,
            nodes,
            len: updates.len(),
        })
    }
    pub(super) fn commit_updates(&mut self, prepared: PreparedUpdates) -> Result<()> {
        if prepared.owner != self.positions.as_ptr() as usize
            || prepared.old_len != self.heap.len()
            || prepared.old_age != self.last_age
        {
            return Err(Error::IdentityMismatch);
        }
        // All possible refusal precedes the first update. No allocation or
        // checked arithmetic follows: prepare reserved every slot and age.
        for node in prepared.nodes[..prepared.len].iter().flatten().copied() {
            let key_slot = (node.key.layer as usize) * PER_LAYER
                + match node.key.expert {
                    Some(expert) => expert as usize * 3 + node.key.role as usize,
                    None => 512 * 3 + node.key.role as usize,
                };
            let position = self.positions[key_slot];
            if position == ABSENT {
                let position = self.heap.len();
                self.heap.push(node);
                self.positions[key_slot] = position;
                self.sift_up(position);
            } else {
                self.heap[position].age = node.age;
                self.sift_down(position);
            }
            self.last_age = node.age;
        }
        Ok(())
    }
    fn swap(&mut self, first: usize, second: usize) {
        self.heap.swap(first, second);
        for position in [first, second] {
            let key = self.heap[position].key;
            let key_slot = key.layer as usize * PER_LAYER
                + match key.expert {
                    Some(expert) => expert as usize * 3 + key.role as usize,
                    None => 512 * 3 + key.role as usize,
                };
            self.positions[key_slot] = position;
        }
    }
    fn sift_up(&mut self, mut position: usize) {
        while position != 0 {
            let parent = (position - 1) / 2;
            if self.heap[parent].age <= self.heap[position].age {
                break;
            }
            self.swap(parent, position);
            position = parent;
        }
    }
    fn sift_down(&mut self, mut position: usize) {
        loop {
            let left = position * 2 + 1;
            if left >= self.heap.len() {
                break;
            }
            let right = left + 1;
            let child = if right < self.heap.len() && self.heap[right].age < self.heap[left].age {
                right
            } else {
                left
            };
            if self.heap[position].age <= self.heap[child].age {
                break;
            }
            self.swap(position, child);
            position = child;
        }
    }
    pub(super) fn remove(&mut self, key: MoeWeightDescriptor) -> Result<()> {
        let position = self.position(key)?.ok_or(Error::IdentityMismatch)?;
        self.positions[slot(key)?] = ABSENT;
        let last = self.heap.pop().ok_or(Error::IdentityMismatch)?;
        if position < self.heap.len() {
            self.heap[position] = last;
            self.positions[slot(last.key)?] = position;
            if position > 0 && self.heap[position].age < self.heap[(position - 1) / 2].age {
                self.sift_up(position);
            } else {
                self.sift_down(position);
            }
        }
        Ok(())
    }
    pub(super) fn oldest(
        &self,
        protected: &[MoeWeightDescriptor],
    ) -> Result<Option<MoeWeightDescriptor>> {
        self.search(protected).map(|(key, _)| key)
    }
    fn search(
        &self,
        protected: &[MoeWeightDescriptor],
    ) -> Result<(Option<MoeWeightDescriptor>, usize)> {
        if protected.len() > MAX_PROTECTED {
            return Err(Error::InvalidDimension);
        }
        for &key in protected {
            let _ = slot(key)?;
        }
        if self.heap.is_empty() {
            return Ok((None, 0));
        }
        let mut frontier = [0usize; MAX_PROTECTED + 1];
        let mut len = 1;
        let mut visits = 0;
        while len != 0 {
            let mut minimum = 0;
            for i in 1..len {
                if self.heap[frontier[i]].age < self.heap[frontier[minimum]].age {
                    minimum = i;
                }
            }
            let position = frontier[minimum];
            len -= 1;
            frontier[minimum] = frontier[len];
            visits += 1;
            let node = self.heap[position];
            if !protected.contains(&node.key) {
                return Ok((Some(node.key), visits));
            }
            for child in [position * 2 + 1, position * 2 + 2] {
                if child < self.heap.len() {
                    // At most P protected nodes are expanded, so the frontier
                    // can contain at most P+1 nodes. No resident scan occurs.
                    if len == frontier.len() {
                        return Err(Error::IdentityMismatch);
                    }
                    frontier[len] = child;
                    len += 1;
                }
            }
        }
        Ok((None, visits))
    }
    #[cfg(test)]
    pub(super) fn oldest_with_visits(
        &self,
        protected: &[MoeWeightDescriptor],
    ) -> Result<(Option<MoeWeightDescriptor>, usize)> {
        self.search(protected)
    }
    #[cfg(test)]
    pub(super) fn validate_coherence(&self) -> bool {
        if self.heap.len() > self.limit || self.positions.len() != MAX_KEYS {
            return false;
        }
        let mut occupied = 0;
        for (key_slot, &position) in self.positions.iter().enumerate() {
            if position != ABSENT {
                occupied += 1;
                if self
                    .heap
                    .get(position)
                    .is_none_or(|node| slot(node.key).ok() != Some(key_slot))
                {
                    return false;
                }
            }
        }
        occupied == self.heap.len()
            && self.heap.iter().enumerate().all(|(i, node)| {
                slot(node.key).is_ok_and(|key_slot| self.positions[key_slot] == i)
                    && (i == 0 || self.heap[(i - 1) / 2].age < node.age)
                    && node.age <= self.last_age
            })
    }
}

#[cfg(test)]
#[path = "cache_lru_index_sdet.rs"]
mod tests;

impl LruIndex {
    /// Seed only the already reserved, empty index from completed actual owners.
    /// This mutates metadata in an unpublished constructor; refusal restores empty.
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn seed_existing(
        &mut self, actual_age: u64,
        entries: impl Iterator<Item = (MoeWeightDescriptor, u64)>,
    ) -> Result<()> {
        if !self.heap.is_empty() || self.last_age != 0 || self.positions.len() != MAX_KEYS
            || self.positions.iter().any(|&p| p != ABSENT)
        { return Err(Error::IdentityMismatch); }
        let operation = (|| {
            for (key, age) in entries {
                let key_slot = slot(key)?;
                if age == 0 || age > actual_age || self.positions[key_slot] != ABSENT {
                    return Err(Error::IdentityMismatch);
                }
                if self.heap.len() >= self.limit || self.heap.len() >= self.heap.capacity() {
                    return Err(Error::InputAllocation);
                }
                self.positions[key_slot] = self.heap.len();
                self.heap.push(Node { key, age });
            }
            // In-place unstable sort allocates no auxiliary owner; values are the
            // real prior Entry ages, never reminted from iteration order.
            self.heap.sort_unstable_by_key(|node| node.age);
            if self.heap.windows(2).any(|pair| pair[0].age == pair[1].age) {
                return Err(Error::IdentityMismatch);
            }
            for (position, node) in self.heap.iter().enumerate() {
                self.positions[slot(node.key)?] = position;
            }
            self.last_age = actual_age;
            if !self.seed_coherent(actual_age) { return Err(Error::IdentityMismatch); }
            Ok(())
        })();
        if operation.is_err() {
            self.heap.clear();
            self.positions.fill(ABSENT);
            self.last_age = 0;
        }
        operation
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn seed_coherent(&self, actual_age: u64) -> bool {
        if self.heap.len() > self.limit || self.positions.len() != MAX_KEYS
            || self.last_age > actual_age { return false; }
        let occupied = self.positions.iter().filter(|&&p| p != ABSENT).count();
        occupied == self.heap.len()
            && self.positions.iter().enumerate().all(|(key_slot, &position)| {
                position == ABSENT || self.heap.get(position)
                    .is_some_and(|node| slot(node.key).ok() == Some(key_slot))
            })
            && self.heap.iter().enumerate().all(|(i, node)| {
                node.age != 0 && node.age <= self.last_age
                    && slot(node.key).is_ok_and(|key_slot| self.positions[key_slot] == i)
                    && (i == 0 || self.heap[(i - 1) / 2].age < node.age)
            })
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn matches_existing(
        &self, actual_age: u64,
        entries: impl Iterator<Item = (MoeWeightDescriptor, u64)>,
    ) -> Result<usize> {
        if !self.seed_coherent(actual_age) { return Err(Error::IdentityMismatch); }
        let mut count = 0usize;
        for (key, age) in entries {
            if self.entry_age(key)? != Some(age) || age > actual_age {
                return Err(Error::IdentityMismatch);
            }
            count = count.checked_add(1).ok_or(Error::Overflow)?;
        }
        if count != self.len() { return Err(Error::IdentityMismatch); }
        Ok(count)
    }
}
