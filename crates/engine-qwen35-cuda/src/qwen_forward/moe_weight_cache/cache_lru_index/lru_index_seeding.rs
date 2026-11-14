//! Seeding of an empty `LruIndex` from entries that already exist on the device: used by constructors that fill the
//! cache before it is published. A refused seed restores the empty state, and `matches_existing` lets a test prove
//! the index equals the actual owners.

use super::{ABSENT, Error, LruIndex, MAX_KEYS, MoeWeightDescriptor, Node, Result, slot};

impl LruIndex {
    /// Seed only the already reserved, empty index from completed actual owners.
    /// This mutates metadata in an unpublished constructor; refusal restores empty.
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(in super::super) fn seed_existing(
        &mut self,
        actual_age: u64,
        entries: impl Iterator<Item = (MoeWeightDescriptor, u64)>,
    ) -> Result<()> {
        if !self.is_pristine() {
            return Err(Error::IdentityMismatch);
        }
        let operation = self.load_seed(actual_age, entries);
        if operation.is_err() {
            self.heap.clear();
            self.positions.fill(ABSENT);
            self.last_age = 0;
        }
        operation
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn is_pristine(&self) -> bool {
        self.heap.is_empty()
            && self.last_age == 0
            && self.positions.len() == MAX_KEYS
            && !self.positions.iter().any(|&p| p != ABSENT)
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn load_seed(&mut self, actual_age: u64, entries: impl Iterator<Item = (MoeWeightDescriptor, u64)>) -> Result<()> {
        for (key, age) in entries {
            self.seed_insert(key, age, actual_age)?;
        }
        self.seed_finish(actual_age)
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn seed_insert(&mut self, key: MoeWeightDescriptor, age: u64, actual_age: u64) -> Result<()> {
        let key_slot = slot(key)?;
        if age == 0 || age > actual_age || self.positions[key_slot] != ABSENT {
            return Err(Error::IdentityMismatch);
        }
        if self.heap.len() >= self.limit || self.heap.len() >= self.heap.capacity() {
            return Err(Error::InputAllocation);
        }
        self.positions[key_slot] = self.heap.len();
        self.heap.push(Node { key, age });
        Ok(())
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn seed_finish(&mut self, actual_age: u64) -> Result<()> {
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
        if !self.seed_coherent(actual_age) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn seed_coherent(&self, actual_age: u64) -> bool {
        if self.heap.len() > self.limit || self.positions.len() != MAX_KEYS || self.last_age > actual_age {
            return false;
        }
        self.positions_coherent() && self.heap_coherent()
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn positions_coherent(&self) -> bool {
        let occupied = self.positions.iter().filter(|&&p| p != ABSENT).count();
        occupied == self.heap.len()
            && self.positions.iter().enumerate().all(|(key_slot, &position)| {
                position == ABSENT || self.heap.get(position).is_some_and(|node| slot(node.key).ok() == Some(key_slot))
            })
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn heap_coherent(&self) -> bool {
        self.heap.iter().enumerate().all(|(i, node)| {
            node.age != 0
                && node.age <= self.last_age
                && slot(node.key).is_ok_and(|key_slot| self.positions[key_slot] == i)
                && (i == 0 || self.heap[(i - 1) / 2].age < node.age)
        })
    }
    #[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(in super::super) fn matches_existing(
        &self,
        actual_age: u64,
        entries: impl Iterator<Item = (MoeWeightDescriptor, u64)>,
    ) -> Result<usize> {
        if !self.seed_coherent(actual_age) {
            return Err(Error::IdentityMismatch);
        }
        let mut count = 0usize;
        for (key, age) in entries {
            if self.entry_age(key)? != Some(age) || age > actual_age {
                return Err(Error::IdentityMismatch);
            }
            count = count.checked_add(1).ok_or(Error::Overflow)?;
        }
        if count != self.len() {
            return Err(Error::IdentityMismatch);
        }
        Ok(count)
    }
}
