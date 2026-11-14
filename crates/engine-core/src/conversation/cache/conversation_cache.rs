//! Behaviour of the parked-conversation cache: byte and slot accounting, the retained K/V reuse buffers, best-prefix
//! lookup, making room by eviction, removal of superseded copies and `put`.
//! Pure CPU policy; the types and the `ParkedConversation` trait it works on are in the parent `cache` module.

use super::{
    CheckpointKey, ConversationCache, ConversationImageKey, ConversationKv, ConversationKvReuse, Match,
    ParkedConversation, VecDeque, prefix_len,
};

/// The checkpoint with the most tokens (the first of them on a tie).
fn deepest_key<'a>(keys: impl IntoIterator<Item = CheckpointKey<'a>>) -> Option<CheckpointKey<'a>> {
    let mut deepest: Option<CheckpointKey<'a>> = None;
    for key in keys {
        if deepest.is_none_or(|d| key.ids.len() > d.ids.len()) {
            deepest = Some(key);
        }
    }
    deepest
}

impl<E: ParkedConversation> ConversationCache<E> {
    pub fn new(budget: usize, slots: usize) -> Self {
        Self {
            budget,
            slots,
            bytes: 0,
            evictions: 0,
            superseded: 0,
            entries: VecDeque::new(),
            reuse: ConversationKvReuse::default(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.budget != 0 && self.slots != 0
    }
    pub fn budget(&self) -> usize {
        self.budget
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    /// Parked entries plus retained active buffers.
    pub fn bytes(&self) -> usize {
        self.bytes + self.reuse.bytes()
    }
    pub fn size(&self) -> usize {
        self.entries.len()
    }
    pub fn evictions(&self) -> usize {
        self.evictions
    }
    pub fn superseded(&self) -> usize {
        self.superseded
    }
    pub fn retained_bytes(&self) -> usize {
        self.reuse.bytes()
    }
    pub fn entry(&self, index: usize) -> Option<&E> {
        self.entries.get(index)
    }

    /// Retain only the restored K/V buffers, not duplicate running
    /// checkpoints. This optimisation never evicts a parked conversation to
    /// make itself fit.
    pub fn retain(&mut self, kv: Vec<ConversationKv>, tokens: i64) {
        self.reuse = ConversationKvReuse::default();
        let candidate = ConversationKvReuse { kv, captured_tokens: tokens, unchanged_tokens: tokens };
        if self.enabled() && self.budget.checked_sub(self.bytes).is_some_and(|room| candidate.bytes() <= room) {
            self.reuse = candidate;
        }
    }

    pub fn limit_reuse(&mut self, first_dirty: i64) {
        self.reuse.unchanged_tokens = self.reuse.unchanged_tokens.min(first_dirty);
        if self.reuse.unchanged_tokens <= 0 {
            self.reuse = ConversationKvReuse::default();
        }
    }

    pub fn take_reuse(&mut self) -> ConversationKvReuse {
        std::mem::take(&mut self.reuse)
    }

    /// Non-mutating reservation check. `held` is an incoming image removed
    /// with `take` but still alive during the exchange.
    pub fn can_fit(&self, incoming: usize, held: usize) -> bool {
        self.enabled()
            && held <= self.budget
            && incoming <= self.budget - held
            && self.entries.len() < self.slots
            && self.bytes() <= self.budget - held - incoming
    }

    /// Best reusable prefix among parked conversations. Ties prefer the most
    /// recently parked branch; the caller prefers its already-active state
    /// when that offers the same prefix length.
    pub fn best<T>(&self, prompt: &[T], images: &[ConversationImageKey], cvec: bool) -> Match
    where
        T: Copy,
        i64: From<T>,
    {
        let mut best = Match::default();
        for index in (0..self.entries.len()).rev() {
            let entry = &self.entries[index];
            if entry.cvec() != cvec {
                continue;
            }
            let n = prefix_len(entry.live_ids(), entry.live_images(), prompt, images);
            if n > best.tokens {
                best = Match { index, tokens: n, live: true };
            }
            for key in entry.checkpoint_keys() {
                let n = prefix_len(key.ids, key.imgs, prompt, images);
                if n > best.tokens {
                    best = Match { index, tokens: n, live: false };
                }
            }
        }
        best
    }

    /// Remove and return the entry at `index` (`None` when out of range).
    pub fn take(&mut self, index: usize) -> Option<E> {
        let out = self.entries.remove(index)?;
        self.bytes -= out.bytes();
        Some(out)
    }

    /// Reserve before allocating a snapshot. `held` counts an incoming image
    /// still alive during the exchange against RAM too. Optional retained
    /// buffers go first, then parked conversations oldest first.
    pub fn make_room(&mut self, incoming: usize, held: usize) -> bool {
        if !self.enabled() || held > self.budget || incoming > self.budget - held {
            return false;
        }
        if self.bytes() > self.budget - held - incoming {
            self.reuse = ConversationKvReuse::default();
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.slots || self.bytes > self.budget - held - incoming)
        {
            if let Some(oldest) = self.entries.pop_front() {
                self.bytes -= oldest.bytes();
            }
            self.evictions += 1;
        }
        true
    }

    /// #342: drop the parked entries an outgoing conversation (its live tokens
    /// and checkpoint chain) supersedes: the same conversation a turn back,
    /// whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    /// is the tail the client rewrote and checkpoints older than that one. An
    /// entry without checkpoints, or whose deepest checkpoint the outgoing
    /// chain does not hold (another conversation that only shares the system
    /// prompt's root), is kept. Returns how many were dropped.
    pub fn drop_superseded(
        &mut self,
        ids: &[i32],
        images: &[ConversationImageKey],
        checkpoints: &[CheckpointKey<'_>],
        cvec: bool,
    ) -> usize {
        let held = |c: &CheckpointKey<'_>| {
            (c.ids == ids && c.imgs == images) || checkpoints.iter().any(|k| k.ids == c.ids && k.imgs == c.imgs)
        };
        let mut dropped = 0;
        let mut i = 0;
        while i < self.entries.len() {
            let entry = &self.entries[i];
            let deepest = deepest_key(entry.checkpoint_keys());
            let superseded = entry.cvec() == cvec && deepest.is_some_and(|d| !d.ids.is_empty() && held(&d));
            if superseded {
                if let Some(entry) = self.entries.remove(i) {
                    self.bytes -= entry.bytes();
                }
                dropped += 1;
                continue;
            }
            i += 1;
        }
        self.superseded += dropped;
        dropped
    }

    /// Park `image`. On refusal (disabled cache, oversized image, impossible
    /// reservation) the image is handed back and nothing is dropped.
    #[allow(clippy::result_large_err)]
    pub fn put(&mut self, image: E, held: usize) -> Result<(), E> {
        let n = image.bytes();
        if !self.enabled() || held > self.budget || n > self.budget - held {
            return Err(image); // make_room's refusal, first
        }
        // `image` is not an entry yet, so superseding borrows it freely.
        let keys = image.checkpoint_keys();
        self.drop_superseded(image.live_ids(), image.live_images(), &keys, image.cvec());
        if !self.make_room(n, held) {
            return Err(image);
        }
        self.entries.push_back(image);
        self.bytes += n;
        Ok(())
    }
}
