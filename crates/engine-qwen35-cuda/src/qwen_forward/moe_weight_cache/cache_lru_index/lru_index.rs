//! The bounded min-heap behind the per-matrix expert LRU: ages by descriptor slot, atomic batch update (prepare then
//! commit), removal, and the oldest-key search that skips the protected keys of the current round. It is the only
//! eviction order of the MoE cache, so the slot count and the heap/position coherence are checked here.

use super::{
    ABSENT, Error, HOST_LIMIT, LruIndex, MAX_KEYS, MAX_PROTECTED, MoeWeightDescriptor, Node, PER_LAYER,
    PreparedUpdates, Result, slot,
};

impl LruIndex {
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(in super::super) fn new() -> Result<Self> {
        Self::with_capacity(MAX_KEYS)
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn with_capacity(limit: usize) -> Result<Self> {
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
        heap.try_reserve_exact(limit).map_err(|_| Error::InputAllocation)?;
        let mut positions = Vec::new();
        positions.try_reserve_exact(MAX_KEYS).map_err(|_| Error::InputAllocation)?;
        positions.resize(MAX_KEYS, ABSENT);
        let index = Self { heap, positions, limit, last_age: 0 };
        if index.metadata_bytes()? > HOST_LIMIT {
            return Err(Error::InputAllocation);
        }
        Ok(index)
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(in super::super) fn metadata_bytes(&self) -> Result<usize> {
        self.heap
            .capacity()
            .checked_mul(std::mem::size_of::<Node>())
            .and_then(|n| n.checked_add(self.positions.capacity().checked_mul(std::mem::size_of::<usize>())?))
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::Overflow)
    }
    pub(in super::super) fn len(&self) -> usize {
        self.heap.len()
    }
    pub(super) fn position(&self, key: MoeWeightDescriptor) -> Result<Option<usize>> {
        let index = self.positions[slot(key)?];
        if index == ABSENT {
            return Ok(None);
        }
        if self.heap.get(index).is_none_or(|node| node.key != key) {
            return Err(Error::IdentityMismatch);
        }
        Ok(Some(index))
    }
    pub(in super::super) fn entry_age(&self, key: MoeWeightDescriptor) -> Result<Option<u64>> {
        self.position(key).map(|position| position.map(|p| self.heap[p].age))
    }
    pub(in super::super) fn prepare_updates(&self, updates: &[(MoeWeightDescriptor, u64)]) -> Result<PreparedUpdates> {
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
            let is_new = self.admit_update(updates, index)?;
            additional += usize::from(is_new);
            nodes[index] = Some(Node { key, age: next_age });
        }
        if self.heap.len().checked_add(additional).ok_or(Error::Overflow)? > self.limit {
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
    /// Refuses a repeated key slot inside one batch; reports whether the key is not yet resident.
    fn admit_update(&self, updates: &[(MoeWeightDescriptor, u64)], index: usize) -> Result<bool> {
        let key = updates[index].0;
        let key_slot = slot(key)?;
        for &(prior, _) in &updates[..index] {
            if slot(prior)? == key_slot {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(self.position(key)?.is_none())
    }
    pub(in super::super) fn commit_updates(&mut self, prepared: PreparedUpdates) -> Result<()> {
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
    pub(super) fn swap(&mut self, first: usize, second: usize) {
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
    pub(super) fn sift_up(&mut self, mut position: usize) {
        while position != 0 {
            let parent = (position - 1) / 2;
            if self.heap[parent].age <= self.heap[position].age {
                break;
            }
            self.swap(parent, position);
            position = parent;
        }
    }
    pub(super) fn sift_down(&mut self, mut position: usize) {
        loop {
            let left = position * 2 + 1;
            if left >= self.heap.len() {
                break;
            }
            let right = left + 1;
            let child =
                if right < self.heap.len() && self.heap[right].age < self.heap[left].age { right } else { left };
            if self.heap[position].age <= self.heap[child].age {
                break;
            }
            self.swap(position, child);
            position = child;
        }
    }
    pub(in super::super) fn remove(&mut self, key: MoeWeightDescriptor) -> Result<()> {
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
    pub(in super::super) fn oldest(&self, protected: &[MoeWeightDescriptor]) -> Result<Option<MoeWeightDescriptor>> {
        self.search(protected).map(|(key, _)| key)
    }
    fn frontier_minimum(&self, frontier: &[usize; MAX_PROTECTED + 1], len: usize) -> usize {
        let mut minimum = 0;
        for i in 1..len {
            if self.heap[frontier[i]].age < self.heap[frontier[minimum]].age {
                minimum = i;
            }
        }
        minimum
    }
    fn expand_children(
        &self,
        frontier: &mut [usize; MAX_PROTECTED + 1],
        mut len: usize,
        position: usize,
    ) -> Result<usize> {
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
        Ok(len)
    }
    pub(super) fn search(&self, protected: &[MoeWeightDescriptor]) -> Result<(Option<MoeWeightDescriptor>, usize)> {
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
            let minimum = self.frontier_minimum(&frontier, len);
            let position = frontier[minimum];
            len -= 1;
            frontier[minimum] = frontier[len];
            visits += 1;
            let node = self.heap[position];
            if !protected.contains(&node.key) {
                return Ok((Some(node.key), visits));
            }
            len = self.expand_children(&mut frontier, len, position)?;
        }
        Ok((None, visits))
    }
    #[cfg(test)]
    pub(in super::super) fn oldest_with_visits(
        &self,
        protected: &[MoeWeightDescriptor],
    ) -> Result<(Option<MoeWeightDescriptor>, usize)> {
        self.search(protected)
    }
    #[cfg(test)]
    pub(in super::super) fn validate_coherence(&self) -> bool {
        if self.heap.len() > self.limit || self.positions.len() != MAX_KEYS {
            return false;
        }
        let mut occupied = 0;
        for (key_slot, &position) in self.positions.iter().enumerate() {
            if position != ABSENT {
                occupied += 1;
                if self.heap.get(position).is_none_or(|node| slot(node.key).ok() != Some(key_slot)) {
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
