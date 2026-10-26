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
mod tests {
    use super::*;

    fn image(ids: &[i32]) -> SavedConversation {
        image_mode(ids, true)
    }
    fn image_mode(ids: &[i32], cvec: bool) -> SavedConversation {
        let mut s = SavedConversation::default();
        s.live.ids = ids.to_vec();
        s.live.gdn = vec![7; 64];
        s.cvec = cvec;
        s
    }
    fn cp(ids: &[i32]) -> ConversationCheckpoint {
        ConversationCheckpoint {
            ids: ids.to_vec(),
            ..Default::default()
        }
    }
    fn with(prefix: &[i32], more: &[i32]) -> Vec<i32> {
        let mut v = prefix.to_vec();
        v.extend_from_slice(more);
        v
    }
    fn exact_kv_layers() -> Vec<ConversationKv> {
        let mut layer = ConversationKv::default();
        layer.k.resize(400, 0).unwrap();
        vec![layer]
    }
    const A: [i64; 4] = [1, 2, 3, 4];
    const B: [i64; 4] = [9, 8, 7, 6];

    #[test]
    fn retained_buffers_count_against_bytes_but_not_slots() {
        let layers = exact_kv_layers();
        let retained = layers.capacity() * size_of::<ConversationKv>() + layers[0].bytes();
        let parked = image(&[1, 2, 3]).bytes();
        let mut cache = ConversationCache::new(retained + parked, 4);
        assert!(
            cache.put(image(&[1, 2, 3]), 0).is_ok(),
            "park before retaining active storage"
        );
        cache.retain(layers, 16);
        assert!(
            cache.bytes() == retained + parked && cache.size() == 1,
            "active retained storage consumes bytes but no parked slot"
        );
        cache.limit_reuse(9);
        cache.limit_reuse(12);
        let reuse = cache.take_reuse();
        assert_eq!(
            reuse.unchanged_tokens, 9,
            "a later continuation cannot undo a rewind's dirty boundary"
        );
        assert_eq!(
            cache.bytes(),
            parked,
            "taking retained buffers releases their budget accounting"
        );
        cache.retain(reuse.kv, 16);
        assert!(
            !cache.can_fit(parked, 0),
            "retained storage is counted when checking a capture without eviction"
        );
        assert!(
            cache.retained_bytes() == retained && cache.size() == 1 && cache.evictions() == 0,
            "optional reuse admission does not evict or release anything"
        );
        assert!(
            !cache.can_fit(usize::MAX, 0) && !cache.can_fit(1, usize::MAX),
            "non-mutating reservation rejects overflow"
        );
        assert!(
            cache.make_room(parked, 0),
            "reservation can discard optional active buffers"
        );
        assert!(
            cache.retained_bytes() == 0 && cache.size() == 1 && cache.evictions() == 0,
            "pressure drops retained storage before evicting parked conversations"
        );
    }

    #[test]
    fn a_b_a_recovery_and_slot_eviction() {
        let mut cache = ConversationCache::new(1024, 2);
        assert!(cache.put(image(&[1, 2, 3]), 0).is_ok(), "park A");
        assert!(cache.put(image(&[9, 8, 7]), 0).is_ok(), "park B");
        let m = cache.best(&A, &[], true);
        assert!(m.tokens == 3 && m.live, "A/B/A: recover A");
        let restored = cache.take(m.index).unwrap();
        assert_eq!(
            restored.live.ids,
            vec![1, 2, 3],
            "taking selected A preserves identity"
        );
        assert!(
            cache.size() == 1 && cache.best(&B, &[], true).tokens == 3,
            "B remains parked"
        );
        assert_eq!(
            cache.bytes(),
            image(&[9, 8, 7]).bytes(),
            "byte accounting after take"
        );
        assert!(cache.put(restored, 0).is_ok(), "park returned A as newest");
        assert!(
            cache.put(image(&[5, 6]), 0).is_ok(),
            "evict oldest by slot limit"
        );
        assert!(
            cache.best(&B, &[], true).tokens == 0 && cache.best(&A, &[], true).tokens == 3,
            "B evicted before A"
        );
        assert_eq!(cache.evictions(), 1, "eviction counter");
    }

    #[test]
    fn checkpoints_steering_and_boundary_rules() {
        let mut s = image(&[1, 2, 3]);
        s.checkpoints.push(cp(&[1, 2]));
        let mut cache = ConversationCache::new(4096, 4);
        cache.put(s, 0).unwrap();
        let m = cache.best(&[1i64, 2, 9, 4], &[], true);
        assert!(
            m.tokens == 2 && !m.live,
            "edited suffix falls back to parked checkpoint"
        );
        assert_eq!(
            cache.best(&A, &[], true).tokens,
            3,
            "live prefix beats shorter checkpoint"
        );
        assert_eq!(
            cache.best(&A, &[], false).tokens,
            0,
            "steering mode is isolated"
        );
        assert_eq!(
            cache.best(&[1i64, 2], &[], true).tokens,
            0,
            "equal-length checkpoint cannot consume last token"
        );
        assert_eq!(
            cache.best(&[1i64], &[], true).tokens,
            0,
            "short prompt cannot match"
        );
        assert_eq!(
            cache.best::<i64>(&[], &[], true).tokens,
            0,
            "empty prompt cannot match"
        );
        cache.put(image(&[1, 2, 3]), 0).unwrap();
        assert_eq!(
            cache.best(&A, &[], true).index,
            1,
            "ties prefer most recently parked"
        );
    }

    #[test]
    fn image_identity_is_part_of_the_prefix() {
        let mut s = image(&[1, 2, 3]);
        s.live.imgs = vec![ConversationImageKey {
            start: 1,
            hash: 123,
        }];
        let mut cache = ConversationCache::new(1024, 3);
        cache.put(s, 0).unwrap();
        let key = |start, hash| ConversationImageKey { start, hash };
        assert_eq!(
            cache.best(&A, &[key(1, 123)], true).tokens,
            3,
            "same image can resume"
        );
        assert_eq!(
            cache.best(&A, &[key(1, 124)], true).tokens,
            0,
            "different image pixels invalidate same pad tokens"
        );
        assert_eq!(
            cache.best(&A, &[], true).tokens,
            0,
            "missing image invalidates prefix"
        );
        assert_eq!(
            cache.best(&A, &[key(1, 123), key(2, 45)], true).tokens,
            0,
            "additional image in cached prefix invalidates"
        );
        assert_eq!(
            cache.best(&A, &[key(1, 123), key(3, 45)], true).tokens,
            3,
            "image after cached prefix does not invalidate"
        );
    }

    #[test]
    fn in_flight_image_is_counted_during_an_exchange() {
        let one = image(&[1, 2, 3]).bytes();
        let mut cache = ConversationCache::new(one * 2, 8);
        cache.put(image(&[1, 2, 3]), 0).unwrap();
        cache.put(image(&[9, 8, 7]), 0).unwrap();
        assert_eq!(
            cache.bytes(),
            one * 2,
            "budget holds two exact-sized images"
        );
        let held = cache.take(cache.best(&A, &[], true).index).unwrap();
        assert!(
            cache.make_room(one, held.bytes()),
            "count in-flight image when reserving outgoing snapshot"
        );
        assert_eq!(
            cache.size(),
            0,
            "in-flight reservation evicts otherwise fitting B"
        );
        assert!(
            cache.put(image(&[5, 6, 7]), held.bytes()).is_ok(),
            "insert with in-flight accounting"
        );
        assert!(
            cache.bytes() + held.bytes() <= one * 2,
            "exchange obeys byte budget"
        );
        assert!(
            !cache.make_room(one + 1, one),
            "oversized exchange rejected"
        );
        assert_eq!(
            cache.size(),
            1,
            "oversized snapshot does not evict useful entries"
        );
        let mut huge = image(&[1]);
        huge.live.gdn = vec![0; one * 3];
        let back = cache.put(huge, 0).unwrap_err();
        assert_eq!(back.live.ids, vec![1], "a refused image is handed back");
        assert_eq!(cache.size(), 1, "oversized put leaves cache unchanged");
        assert!(
            !cache.make_room(0, one * 2 + 1),
            "held larger than budget cannot underflow"
        );
    }

    /// Upstream 41cf05a0 `940011da`: a full cache dropped the new snapshot instead of evicting for it. Full by slots or by bytes, the
    /// oldest conversation goes and the new one is parked; only an image that cannot fit at all is refused, and then nothing is dropped.
    #[test]
    fn a_full_cache_evicts_the_oldest_for_the_new_snapshot_by_slots_and_by_bytes() {
        let one = image(&[1, 2, 3]).bytes();
        // full by bytes (slots to spare): three images do not fit in 2.5
        let mut cache = ConversationCache::new(one * 5 / 2, 8);
        cache.put(image(&[1, 1, 1]), 0).unwrap();
        cache.put(image(&[2, 2, 2]), 0).unwrap();
        assert_eq!((cache.size(), cache.evictions()), (2, 0));
        cache.put(image(&[3, 3, 3]), 0).unwrap();
        assert_eq!((cache.size(), cache.evictions()), (2, 1), "the oldest went, the new one stayed");
        assert_eq!(cache.best(&[1, 1, 1, 0], &[], true).tokens, 0);
        assert_eq!(cache.best(&[2, 2, 2, 0], &[], true).tokens, 3);
        assert_eq!(cache.best(&[3, 3, 3, 0], &[], true).tokens, 3);
        assert!(cache.bytes() <= cache.budget());
        // full by slots (bytes to spare), the same
        let mut cache = ConversationCache::new(one * 100, 2);
        for k in 1..=5 {
            cache.put(image(&[k, k, k]), 0).unwrap();
            assert!(cache.size() <= 2);
            assert_eq!(cache.best(&[k, k, k, 0], &[], true).tokens, 3, "the newest is always parked: {k}");
        }
        assert_eq!(cache.evictions(), 3);
        // an image bigger than the whole budget is refused up front and evicts nothing
        let mut huge = image(&[9]);
        huge.live.gdn = vec![0; one * 200];
        let evictions = cache.evictions();
        assert!(cache.put(huge, 0).is_err());
        assert_eq!((cache.size(), cache.evictions()), (2, evictions));
    }

    #[test]
    fn superseded_copies_of_one_conversation_do_not_push_out_another() {
        // #342: MAIN -> SUB (9 turns) -> MAIN with 4 slots.
        let root = [1, 2, 3, 4];
        let mut main = image(&[]);
        main.live.ids = with(&with(&root, &[10, 11, 12]), &[13, 14]);
        main.checkpoints = vec![cp(&root), cp(&with(&root, &[10, 11, 12]))];
        let mut cache = ConversationCache::new(1 << 20, 4);
        assert!(cache.put(main, 0).is_ok(), "park MAIN");
        let mut history = with(&root, &[20]);
        let mut chain = vec![cp(&root)];
        for turn in 1..=9 {
            chain.push(cp(&history));
            let mut sub = image(&[]);
            sub.live.ids = with(&history, &[900, turn]);
            sub.checkpoints = chain.clone();
            assert!(cache.put(sub, 0).is_ok(), "park SUB turn");
            assert!(cache.size() <= 2, "one parked copy of SUB at a time");
            history = with(&history, &[30, turn]);
        }
        assert!(
            cache.evictions() == 0 && cache.superseded() == 8,
            "8 superseded copies dropped, nothing evicted"
        );
        let prompt: Vec<i64> = with(&with(&root, &[10, 11, 12]), &[13, 14, 15])
            .into_iter()
            .map(i64::from)
            .collect();
        let m = cache.best(&prompt, &[], true);
        assert!(m.tokens == 9 && m.live, "MAIN still restores in full");
        let prompt: Vec<i32> = with(&history, &[40]);
        let s = cache.best(&prompt, &[], true);
        assert_eq!(
            s.tokens,
            history.len() as i64 - 2,
            "SUB resumes from its last turn boundary"
        );
    }

    #[test]
    fn what_is_not_superseded() {
        let mut cache = ConversationCache::new(1 << 20, 8);
        let mut other = image(&[1, 2, 3, 4, 50, 51, 52]);
        other.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 50, 51])];
        cache.put(other, 0).unwrap();
        cache.put(image(&[1, 2, 3, 4, 7, 7]), 0).unwrap(); // no checkpoints
        let mut steered = image_mode(&[1, 2, 3, 4, 60, 61], false);
        steered.checkpoints = vec![cp(&[1, 2, 3, 4, 60])];
        cache.put(steered, 0).unwrap();
        let mut branch = image(&[1, 2, 3, 4, 60, 70, 71]);
        branch.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 60, 70])];
        cache.put(branch, 0).unwrap();
        let mut incoming = image(&[1, 2, 3, 4, 60, 80, 81]);
        incoming.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 60])];
        assert!(
            cache.put(incoming, 0).is_ok(),
            "park a conversation sharing roots with all of them"
        );
        assert!(
            cache.size() == 5 && cache.superseded() == 0,
            "none of them is superseded"
        );
        let mut same_state = image(&[1, 2, 3, 4, 60, 70]); // live equal to the branch's deepest point
        same_state.checkpoints = vec![cp(&[1, 2, 3, 4])];
        assert!(
            cache.put(same_state, 0).is_ok() && cache.superseded() == 1 && cache.size() == 5,
            "the live state equal to an entry's deepest checkpoint supersedes it"
        );
        let mut huge = image(&[1, 2, 3, 4, 60, 80]);
        huge.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 60])];
        huge.live.gdn = vec![0; 2 << 20];
        assert!(
            cache.put(huge, 0).is_err() && cache.size() == 5 && cache.superseded() == 1,
            "an oversized put drops nothing"
        );
    }

    #[test]
    fn disabled_caches_store_nothing() {
        let disabled = ConversationCache::<SavedConversation>::new(0, 4);
        let no_slots = ConversationCache::<SavedConversation>::new(1024, 0);
        assert!(
            !disabled.enabled() && !no_slots.enabled(),
            "both disable switches"
        );
        let (mut disabled, mut no_slots) = (disabled, no_slots);
        assert!(
            disabled.put(image(&[1, 2, 3]), 0).is_err()
                && no_slots.put(image(&[1, 2, 3]), 0).is_err()
        );
        assert_eq!(
            disabled.best(&A, &[], true).tokens,
            0,
            "disabled cache has no matches"
        );
        assert!(!disabled.make_room(0, 0) && !disabled.can_fit(0, 0));
        disabled.retain(exact_kv_layers(), 4);
        assert_eq!(
            disabled.retained_bytes(),
            0,
            "a disabled cache retains nothing"
        );
    }

    #[test]
    fn take_out_of_range_is_none_and_prefix_len_is_generic_over_token_types() {
        let mut cache = ConversationCache::new(1024, 2);
        assert!(cache.take(0).is_none());
        cache.put(image(&[1, 2, 3]), 0).unwrap();
        assert!(cache.take(1).is_none());
        assert_eq!(cache.best(&[1u32, 2, 3, 4], &[], true).tokens, 3);
        assert_eq!(cache.best(&[1i32, 2, 3, 4], &[], true).tokens, 3);
        assert_eq!(
            cache.best(&[1i64, 2, 4, 4], &[], true).tokens,
            0,
            "diverging token"
        );
        assert_eq!(B.len(), 4);
    }

    #[test]
    fn struct_sizes_match_the_64_bit_original_layout() {
        // The accounting charges sizeof(ConversationCheckpoint)/sizeof(ConversationKv)
        // per directory slot; the C++ harness prints 200 and 216 on LP64.
        assert_eq!(size_of::<ConversationCheckpoint>(), 200);
        assert_eq!(size_of::<ConversationKv>(), 216);
        assert_eq!(size_of::<ConversationImageKey>(), 16);
    }
}
