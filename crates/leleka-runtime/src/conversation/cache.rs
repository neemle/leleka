//! CPU-only ownership and matching policy for parked conversations, port of
//! `core/conversation_cache.hpp`. Token equality, image identity and
//! steering (control-vector) mode are all required for reuse.
//!
//! The cache is generic over the parked payload ([`ParkedConversation`]) so
//! the exact same policy serves host-memory snapshots ([`SavedConversation`],
//! the Original's design) and device-resident sessions (the Rust serving
//! actor). Byte accounting uses `capacity()` of the owned vectors, exactly as
//! the original does, so images must be built with exact capacities.

use super::buffer::ConversationBuffer;
use std::collections::VecDeque;
use std::mem::size_of;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConversationImageKey {
    pub start: i64,
    pub hash: u64,
}

/// A saved point of the running state (GDN recurrence, PLE history, QSA
/// indexer tails) that a request resumes its prompt from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationCheckpoint {
    pub ids: Vec<i32>,
    pub imgs: Vec<ConversationImageKey>,
    pub gdn: Vec<u8>,
    pub ple: Vec<u8>,
    pub tails: Vec<u8>,
    pub dead: Vec<u8>,
    pub block_pos: Vec<u8>,
    /// Root-pinned/LRU retention stamp of the checkpoint chain.
    pub used: u64,
    /// Ordinary layer-split checkpoints retain each device's running state.
    /// Whole-session parking is single-GPU and rejects these parts.
    pub stage_parts: Vec<ConversationCheckpoint>,
}

impl ConversationCheckpoint {
    pub fn bytes(&self) -> usize {
        let mut n = self.ids.capacity() * size_of::<i32>()
            + self.imgs.capacity() * size_of::<ConversationImageKey>()
            + self.gdn.capacity()
            + self.ple.capacity()
            + self.tails.capacity()
            + self.dead.capacity()
            + self.block_pos.capacity()
            + self.stage_parts.capacity() * size_of::<ConversationCheckpoint>();
        for part in &self.stage_parts {
            n += part.bytes();
        }
        n
    }
}

/// Identity-layout K/V pages and completed indexer rows of one layer. For
/// streamed layers the source is the authoritative host pool, NOT the
/// replaceable VRAM slots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationKv {
    pub format: i32,
    pub cells: i64,
    pub heads: i64,
    pub head_dim: i64,
    pub page_size: i64,
    pub pooled_rows: i64,
    pub idx_dim: i64,
    pub k: ConversationBuffer,
    pub v: ConversationBuffer,
    pub k_scale: ConversationBuffer,
    pub v_scale: ConversationBuffer,
    pub pooled: ConversationBuffer,
}

impl ConversationKv {
    pub fn bytes(&self) -> usize {
        self.k.bytes()
            + self.v.bytes()
            + self.k_scale.bytes()
            + self.v_scale.bytes()
            + self.pooled.bytes()
    }

    pub fn buffers(&self) -> [&ConversationBuffer; 5] {
        [&self.k, &self.v, &self.k_scale, &self.v_scale, &self.pooled]
    }

    pub fn buffers_mut(&mut self) -> [&mut ConversationBuffer; 5] {
        [
            &mut self.k,
            &mut self.v,
            &mut self.k_scale,
            &mut self.v_scale,
            &mut self.pooled,
        ]
    }
}

/// K/V buffers kept from a restored image so the next capture only rewrites
/// what changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationKvReuse {
    pub kv: Vec<ConversationKv>,
    /// Original image extent for validation, and the earliest subsequent rewrite.
    pub captured_tokens: i64,
    pub unchanged_tokens: i64,
}

impl ConversationKvReuse {
    pub fn bytes(&self) -> usize {
        let mut n = self.kv.capacity() * size_of::<ConversationKv>();
        for layer in &self.kv {
            n += layer.bytes();
        }
        n
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedConversation {
    /// Runtime compatibility only; NOT a model/weights identity or disk schema.
    pub geometry: [i64; 18],
    /// The layer carve the image was captured from; restore requires the same.
    pub layer_lo: i64,
    pub layer_hi: i64,
    pub live: ConversationCheckpoint,
    pub checkpoints: Vec<ConversationCheckpoint>,
    /// Main layers followed by the draft layer.
    pub kv: Vec<ConversationKv>,
    pub cvec: bool,
}

impl Default for SavedConversation {
    fn default() -> Self {
        Self {
            geometry: [0; 18],
            layer_lo: 0,
            layer_hi: 0,
            live: ConversationCheckpoint::default(),
            checkpoints: Vec::new(),
            kv: Vec::new(),
            cvec: true,
        }
    }
}

impl SavedConversation {
    pub fn bytes(&self) -> usize {
        let mut n = self.live.bytes()
            + self.checkpoints.capacity() * size_of::<ConversationCheckpoint>()
            + self.kv.capacity() * size_of::<ConversationKv>();
        for checkpoint in &self.checkpoints {
            n += checkpoint.bytes();
        }
        for layer in &self.kv {
            n += layer.bytes();
        }
        n
    }
}

/// Token and image identity of one saved point.
#[derive(Clone, Copy, Debug)]
pub struct CheckpointKey<'a> {
    pub ids: &'a [i32],
    pub imgs: &'a [ConversationImageKey],
}

/// What the cache needs to know about a parked conversation.
pub trait ParkedConversation {
    fn live_ids(&self) -> &[i32];
    fn live_images(&self) -> &[ConversationImageKey];
    fn checkpoint_keys(&self) -> Vec<CheckpointKey<'_>>;
    /// Steering mode the state was read with; a mismatch is never reusable.
    fn cvec(&self) -> bool;
    /// Bytes charged against the cache budget.
    fn bytes(&self) -> usize;
}

impl ParkedConversation for SavedConversation {
    fn live_ids(&self) -> &[i32] {
        &self.live.ids
    }
    fn live_images(&self) -> &[ConversationImageKey] {
        &self.live.imgs
    }
    fn checkpoint_keys(&self) -> Vec<CheckpointKey<'_>> {
        self.checkpoints
            .iter()
            .map(|c| CheckpointKey {
                ids: &c.ids,
                imgs: &c.imgs,
            })
            .collect()
    }
    fn cvec(&self) -> bool {
        self.cvec
    }
    fn bytes(&self) -> usize {
        SavedConversation::bytes(self)
    }
}

/// Length of the reusable prefix of `prompt` held by a saved point, or 0.
/// The last prompt token always starts the next verify window, so a point at
/// least as long as the prompt never matches. Images wholly inside the point
/// must match one for one; images past it are irrelevant.
pub fn prefix_len<T>(
    ids: &[i32],
    imgs: &[ConversationImageKey],
    prompt: &[T],
    images: &[ConversationImageKey],
) -> i64
where
    T: Copy,
    i64: From<T>,
{
    let n = ids.len();
    if n == 0
        || n >= prompt.len()
        || !ids
            .iter()
            .zip(prompt)
            .all(|(&id, &token)| <i64 as From<i32>>::from(id) == <i64 as From<T>>::from(token))
    {
        return 0;
    }
    let mut j = 0;
    for image in images {
        if image.start >= n as i64 {
            continue;
        }
        if j == imgs.len() {
            return 0;
        }
        let saved = imgs[j];
        j += 1;
        if saved != *image {
            return 0;
        }
    }
    if j != imgs.len() {
        return 0;
    }
    n as i64
}

/// [`prefix_len`] over a [`ConversationCheckpoint`] (`conversation_prefix`).
pub fn conversation_prefix<T>(
    checkpoint: &ConversationCheckpoint,
    prompt: &[T],
    images: &[ConversationImageKey],
) -> i64
where
    T: Copy,
    i64: From<T>,
{
    prefix_len(&checkpoint.ids, &checkpoint.imgs, prompt, images)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Match {
    pub index: usize,
    pub tokens: i64,
    pub live: bool,
}

#[derive(Debug)]
pub struct ConversationCache<E: ParkedConversation = SavedConversation> {
    budget: usize,
    slots: usize,
    bytes: usize,
    evictions: usize,
    superseded: usize,
    /// Least recently active first.
    entries: VecDeque<E>,
    reuse: ConversationKvReuse,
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
        let candidate = ConversationKvReuse {
            kv,
            captured_tokens: tokens,
            unchanged_tokens: tokens,
        };
        if self.enabled()
            && self
                .budget
                .checked_sub(self.bytes)
                .is_some_and(|room| candidate.bytes() <= room)
        {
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
                best = Match {
                    index,
                    tokens: n,
                    live: true,
                };
            }
            for key in entry.checkpoint_keys() {
                let n = prefix_len(key.ids, key.imgs, prompt, images);
                if n > best.tokens {
                    best = Match {
                        index,
                        tokens: n,
                        live: false,
                    };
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
            (c.ids == ids && c.imgs == images)
                || checkpoints
                    .iter()
                    .any(|k| k.ids == c.ids && k.imgs == c.imgs)
        };
        let mut dropped = 0;
        let mut i = 0;
        while i < self.entries.len() {
            let entry = &self.entries[i];
            let mut deepest: Option<CheckpointKey<'_>> = None;
            for key in entry.checkpoint_keys() {
                if deepest.is_none_or(|d| key.ids.len() > d.ids.len()) {
                    deepest = Some(key);
                }
            }
            let superseded =
                entry.cvec() == cvec && deepest.is_some_and(|d| !d.ids.is_empty() && held(&d));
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

#[cfg(test)]
mod tests;
