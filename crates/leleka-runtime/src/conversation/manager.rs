//! Conversation parking, resume and checkpoint policy of `--serve`, port of
//! the conversation block of `generate.cpp` (`park_current`, the resume choice
//! at the head of a request, `checkpoint_at`, the periodic prompt checkpoint
//! and the end-of-request live-state update).
//!
//! State kept between requests:
//!
//!  * `live`: the tokens (and picture identities) the session holds right
//!    now, so a request starting with exactly them continues without a copy;
//!  * `checks`: saved running-state points, each a prefix of `live`; they form
//!    a chain (a radix cache collapsed onto the one branch of history whose
//!    cells the session holds). Its root, the deepest point every request so
//!    far shared (the end of the system prompt in practice), is pinned and the
//!    rest rotate by least recent use ([`eviction_victim`]);
//!  * `cache`: whole parked conversations in host RAM (opt in, byte and slot
//!    budgeted, admitted against physical memory), for switching between
//!    independent conversations without re-reading either.
//!
//! The device is behind [`SessionEngine`], so the identical policy runs
//! against CUDA owners in production, against host memory in tests, and
//! against a synthetic engine in the differential test vs the C++ original.

use super::cache::{
    CheckpointKey, ConversationCache, ConversationCheckpoint, ConversationImageKey,
    ConversationKvReuse, SavedConversation,
};
use super::memory::memory_admit;
use super::model::{ConvError, ConvResult};
use super::retention::eviction_victim;
use super::snapshot::{ConversationView, RestoreOutcome};
use crate::backend::original_prompt::{PromptAction, PromptPath};

/// Everything the policy needs from the device side.
pub trait SessionEngine {
    fn snapshot_bytes(&mut self, view: &ConversationView<'_>) -> ConvResult<usize>;
    fn snapshot_capture_bytes(
        &mut self,
        reuse: &ConversationKvReuse,
        view: &ConversationView<'_>,
    ) -> ConvResult<usize>;
    /// Capture the live session. `reuse` is consumed, including on failure.
    fn snapshot_save(
        &mut self,
        view: &ConversationView<'_>,
        reuse: ConversationKvReuse,
        reused_bytes: &mut usize,
    ) -> ConvResult<SavedConversation>;
    /// Reject an unusable image before anything is overwritten.
    fn snapshot_validate(&mut self, image: &SavedConversation) -> ConvResult<()>;
    fn snapshot_restore(&mut self, image: &SavedConversation) -> RestoreOutcome;
    fn checkpoint_save(&mut self, c: &mut ConversationCheckpoint) -> ConvResult<()>;
    fn checkpoint_restore(&mut self, c: &ConversationCheckpoint) -> ConvResult<()>;
    /// `cudaDeviceSynchronize`.
    fn synchronize(&mut self) -> ConvResult<()>;
    /// `session_zero` plus stream synchronisation: a fresh sequence.
    fn zero_session(&mut self) -> ConvResult<()>;
    /// `mtp.kv_restore(resume)`: the drafter's ring may hold cells past
    /// `resume` from a longer turn; make it consistent with `resume`.
    fn restore_draft(&mut self, resume: usize) -> ConvResult<()>;
    /// Control-vector (steering) state the next request reads with.
    fn set_steering(&mut self, enabled: bool);
    /// Available host physical memory; `None` when unknown.
    fn available_memory(&mut self) -> Option<u64>;
}

/// Serving options (`--prompt-cache`, `--prompt-cache-every`,
/// `--conversation-cache-mib`, `--conversation-cache-slots`,
/// `--conversation-cache-min-free-mib`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationOptions {
    /// Checkpoint chain capacity; 0 turns every conversation feature off.
    pub prompt_cache: i64,
    /// Periodic prompt checkpoints, in tokens; 0 disables them.
    pub prompt_cache_every: i64,
    /// Host RAM for parked conversations; 0 disables parking.
    pub conversation_cache_bytes: usize,
    pub conversation_cache_slots: usize,
    /// Physical memory that must stay free after a snapshot is taken.
    pub conversation_cache_min_free_bytes: u64,
    /// Keep the restored K/V buffers so the next capture rewrites less
    /// (`STRATA_SNAPSHOT_FULL_CAPTURE` unset).
    pub incremental_capture: bool,
    /// `STRATA_CKPT_REREAD`: re-read a checkpoint's tokens instead of
    /// restoring it (a correctness check of the checkpoint).
    pub reread_checkpoints: bool,
}

impl Default for ConversationOptions {
    fn default() -> Self {
        Self {
            prompt_cache: 6,
            prompt_cache_every: 16384,
            conversation_cache_bytes: 0, // opt in: host RAM for independent conversations
            conversation_cache_slots: 4,
            conversation_cache_min_free_bytes: 2560 * 1024 * 1024,
            incremental_capture: true,
            reread_checkpoints: false,
        }
    }
}

/// How the request starts reading its prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestStart {
    /// Prompt tokens that are not read again.
    pub resume: usize,
    /// Resumed from the live session (no copy) rather than a checkpoint.
    pub from_live: bool,
    /// A parked conversation was restored: `(prompt tokens it matched, live)`.
    pub restored: Option<(usize, bool)>,
    /// `STRATA_CKPT_REREAD` only: read `[0, reread_to)` again.
    pub reread_to: Option<usize>,
    /// First token that is actually read.
    pub read_from: usize,
}

/// Prompt positions of the pictures below `limit` (`imgs_below`).
pub fn images_below(all: &[ConversationImageKey], limit: usize) -> Vec<ConversationImageKey> {
    all.iter()
        .filter(|key| key.start < limit as i64)
        .copied()
        .collect()
}

/// The saved point `pre` (tokens and pictures) is exactly the start of
/// `ids`, and at most `ids.len() - 1` long: the last token always starts the
/// first verify window.
pub fn starts_with(
    pre: &[i32],
    pre_imgs: &[ConversationImageKey],
    ids: &[i32],
    req_imgs: &[ConversationImageKey],
) -> bool {
    let l = pre.len();
    if l < 1 || l + 1 > ids.len() || ids[..l] != *pre {
        return false;
    }
    images_below(req_imgs, l) == pre_imgs
}

pub struct ConversationManager {
    options: ConversationOptions,
    live: Vec<i32>,
    live_imgs: Vec<ConversationImageKey>,
    live_ok: bool,
    checks: Vec<ConversationCheckpoint>,
    /// The checkpoints' LRU clock; creation and every use advance it.
    check_clock: u64,
    /// The steering state the live session and the checkpoints were read with.
    cvec_cached: bool,
    cache: ConversationCache<SavedConversation>,
    pp_next_check: i64,
    events: Vec<String>,
}

fn is_allocation(error: &ConvError) -> bool {
    error.0.ends_with("allocation failed")
}

impl ConversationManager {
    pub fn new(options: ConversationOptions) -> Self {
        let budget = if options.prompt_cache > 0 {
            options.conversation_cache_bytes
        } else {
            0
        };
        let cache = ConversationCache::new(budget, options.conversation_cache_slots);
        Self {
            options,
            live: Vec::new(),
            live_imgs: Vec::new(),
            live_ok: false,
            checks: Vec::new(),
            check_clock: 0,
            cvec_cached: true,
            cache,
            pp_next_check: 0,
            events: Vec::new(),
        }
    }

    pub fn options(&self) -> &ConversationOptions {
        &self.options
    }
    pub fn live(&self) -> &[i32] {
        &self.live
    }
    pub fn live_ok(&self) -> bool {
        self.live_ok
    }
    pub fn checkpoints(&self) -> &[ConversationCheckpoint] {
        &self.checks
    }
    pub fn cvec_cached(&self) -> bool {
        self.cvec_cached
    }
    pub fn cache(&self) -> &ConversationCache<SavedConversation> {
        &self.cache
    }
    /// The checkpoints' LRU clock.
    pub fn check_clock(&self) -> u64 {
        self.check_clock
    }
    /// Next prompt position at which a periodic checkpoint is due.
    pub fn next_periodic_checkpoint(&self) -> i64 {
        self.pp_next_check
    }
    /// Operator-facing log lines produced since the last call.
    pub fn take_events(&mut self) -> Vec<String> {
        std::mem::take(&mut self.events)
    }

    /// Drop everything that refers to the device's state (after an unload,
    /// a reset or a fatal device error).
    pub fn invalidate(&mut self) {
        self.live.clear();
        self.live_imgs.clear();
        self.live_ok = false;
        self.checks.clear();
        self.cache = ConversationCache::new(self.cache.budget(), self.cache.slots());
        self.pp_next_check = 0;
    }

    /// Save only on a switch/rewind, not on each continuing request. `held` is
    /// an incoming image that is still alive during the exchange. Anything
    /// recoverable (nothing to park, no room, no RAM, allocation failure)
    /// skips parking and returns `Ok`; a device failure is fatal.
    fn park_current(&mut self, engine: &mut dyn SessionEngine, held: usize) -> ConvResult<()> {
        if !self.cache.enabled() || !self.live_ok || self.live.is_empty() {
            return Ok(());
        }
        let view = ConversationView {
            ids: &self.live,
            images: &self.live_imgs,
            checkpoints: &self.checks,
            cvec: self.cvec_cached,
        };
        let mut reuse = self.cache.take_reuse();
        let fresh_estimate = match engine.snapshot_bytes(&view) {
            Ok(n) => n,
            Err(e) => {
                self.events
                    .push(format!("conversation cache: skip parking ({e})"));
                return Ok(());
            }
        };
        let mut estimate = fresh_estimate;
        if !reuse.kv.is_empty() {
            match engine.snapshot_capture_bytes(&reuse, &view) {
                Ok(n) => estimate = n,
                Err(_) => {
                    reuse = ConversationKvReuse::default();
                    estimate = fresh_estimate;
                }
            }
        }
        // A park carrying its own retained K/V replaces memory the cache
        // already held, so capacity is make_room's call: the with-reuse
        // estimate must stay uncapped, because put() charges that same true
        // size and a capped figure would under-evict and overfill the budget.
        // #342: before make_room evicts oldest-first, the copies of this
        // conversation a turn back go.
        let keys: Vec<CheckpointKey<'_>> = self
            .checks
            .iter()
            .map(|c| CheckpointKey {
                ids: &c.ids,
                imgs: &c.imgs,
            })
            .collect();
        let dropped =
            self.cache
                .drop_superseded(&self.live, &self.live_imgs, &keys, self.cvec_cached);
        if dropped != 0 {
            self.events.push(format!(
                "conversation cache: dropped {dropped} superseded cop{} of this conversation; parked={}",
                if dropped == 1 { "y" } else { "ies" },
                self.cache.size()
            ));
        }
        if !self.cache.make_room(estimate, held) {
            self.events.push(format!(
                "conversation cache: skip parking (snapshot {} MiB exceeds available budget)",
                estimate >> 20
            ));
            return Ok(());
        }
        let floor = self.options.conversation_cache_min_free_bytes;
        let additional = estimate.saturating_sub(reuse.bytes());
        if !memory_admit(engine.available_memory(), additional as u64, floor) {
            self.events.push(format!(
                "conversation cache: skip parking (physical RAM admission; need {} MiB plus {} MiB floor, or telemetry unavailable)",
                additional >> 20,
                floor >> 20
            ));
            return Ok(());
        }
        let mut reused_bytes = 0usize;
        let image = match engine.snapshot_save(&view, reuse, &mut reused_bytes) {
            Ok(image) => image,
            Err(e) if is_allocation(&e) => {
                // The active state has not been touched: continue with normal
                // prompt processing rather than killing a serving process.
                self.events
                    .push("conversation cache: allocation failed; skip parking".into());
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        if !memory_admit(engine.available_memory(), 0, floor) {
            self.events.push(
                "conversation cache: skip parking (physical RAM floor after capture, or telemetry unavailable)".into(),
            );
            return Ok(());
        }
        let snapshot_bytes = image.bytes();
        let tokens = self.live.len();
        let stored = self.cache.put(image, held).is_ok();
        self.events.push(format!(
            "conversation cache: {} {tokens} tokens; parked={} bytes={} evictions={} snapshot_bytes={snapshot_bytes} reused_kv_bytes={reused_bytes}",
            if stored { "parked" } else { "skipped" },
            self.cache.size(),
            self.cache.bytes(),
            self.cache.evictions(),
        ));
        Ok(())
    }

    /// Decide where `ids` starts reading and put the device in that state:
    /// continue the live session, restore a checkpoint, restore a parked
    /// conversation (parking the outgoing one first), or start empty. Any
    /// error is fatal for the request and the device state is then undefined.
    pub fn begin_request(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        want_cvec: bool,
    ) -> ConvResult<RequestStart> {
        let prompt_cache = self.options.prompt_cache > 0;
        let mut resume = 0usize;
        let mut from_live = false;
        if prompt_cache && want_cvec == self.cvec_cached {
            if self.live_ok && starts_with(&self.live, &self.live_imgs, ids, req_imgs) {
                resume = self.live.len();
                from_live = true;
            }
            for c in &self.checks {
                if c.ids.len() > resume && starts_with(&c.ids, &c.imgs, ids, req_imgs) {
                    resume = c.ids.len();
                    from_live = false;
                }
            }
        }
        let parked = self.cache.best(ids, req_imgs, want_cvec);
        let mut incoming = if parked.tokens as usize > resume {
            self.cache.take(parked.index)
        } else {
            None
        };
        // Reject the entire image before parking/overwriting the outgoing
        // state. Invalid entries can safely fall back to the existing prefix.
        if let Some(image) = &incoming
            && let Err(e) = engine.snapshot_validate(image)
        {
            self.events.push(format!(
                "conversation cache: discard invalid snapshot ({e})"
            ));
            incoming = None;
        }
        // Preserve the outgoing branch before any checkpoint rewind, reset or
        // incoming restore overwrites the positional state it requires.
        if !from_live || incoming.is_some() {
            let held = incoming.as_ref().map_or(0, SavedConversation::bytes);
            self.park_current(engine, held)?;
        }
        let mut restored = None;
        if let Some(mut image) = incoming {
            match engine.snapshot_restore(&image) {
                RestoreOutcome::Restored => {}
                // Already prevalidated: a failure here is fatal, never
                // permission to decode from a partially restored session.
                RestoreOutcome::Invalid(e) | RestoreOutcome::TransferFailed(e) => {
                    return Err(ConvError(format!("restoring parked conversation: {e}")));
                }
            }
            self.live = std::mem::take(&mut image.live.ids);
            self.live_imgs = std::mem::take(&mut image.live.imgs);
            self.checks = std::mem::take(&mut image.checkpoints);
            self.cvec_cached = image.cvec;
            resume = parked.tokens as usize;
            from_live = parked.live;
            restored = Some((resume, from_live));
            if self.options.incremental_capture {
                self.cache
                    .retain(std::mem::take(&mut image.kv), self.live.len() as i64);
            }
            self.events.push(format!(
                "conversation cache: restored {resume} tokens ({}); parked={} bytes={}",
                if from_live { "live" } else { "checkpoint" },
                self.cache.size(),
                self.cache.bytes()
            ));
        }
        if want_cvec != self.cvec_cached {
            self.live_ok = false;
            self.checks.clear();
            self.cvec_cached = want_cvec;
        }
        engine.set_steering(want_cvec);
        // This request rewrites every cell from `resume` on, so a checkpoint
        // past it (or not on this prompt's path) no longer has its cells; the
        // ones kept are prefixes of both the old tokens and the new.
        self.checks
            .retain(|c| c.ids.len() <= resume && starts_with(&c.ids, &c.imgs, ids, req_imgs));
        self.live_ok = false; // until this request has finished, the session is in between
        let mut reread_to = None;
        if resume == 0 {
            engine.zero_session()?;
            self.checks.clear();
        } else if !from_live {
            let Some(index) = self.checks.iter().rposition(|k| k.ids.len() == resume) else {
                return Err(ConvError(
                    "restoring a conversation checkpoint failed".into(),
                ));
            };
            self.check_clock += 1;
            self.checks[index].used = self.check_clock;
            if self.options.reread_checkpoints {
                // THE CHECK OF THE CHECKPOINT: read its tokens again from
                // position 0 instead of restoring it; with the expert set
                // fixed the answer must match the restored one token for token.
                engine.zero_session()?;
                reread_to = Some(resume);
                self.events.push(format!(
                    "STRATA_CKPT_REREAD: reading {resume} tokens again instead of restoring"
                ));
            } else {
                let c = &self.checks[index];
                if !c.stage_parts.is_empty() || engine.checkpoint_restore(c).is_err() {
                    return Err(ConvError(
                        "restoring a conversation checkpoint failed".into(),
                    ));
                }
            }
        }
        // KV streaming: the drafter's ring may hold cells past `resume` from a
        // longer turn; the main layers' host copies and slots are always
        // current (every writer writes both), so they need nothing.
        if resume > 0 && reread_to.is_none() {
            engine.restore_draft(resume)?;
        }
        let read_from = if reread_to.is_some() { 0 } else { resume };
        self.cache.limit_reuse(read_from as i64);
        self.pp_next_check = if reread_to.is_some() {
            i64::MAX
        } else {
            resume as i64 + self.options.prompt_cache_every
        };
        Ok(RequestStart {
            resume,
            from_live,
            restored,
            reread_to,
            read_from,
        })
    }

    /// A checkpoint of the state after `ids[..position]`. `Ok` also when
    /// checkpoints are off. An existing checkpoint at the position just
    /// becomes the most recently used.
    pub fn checkpoint_at(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        position: usize,
    ) -> ConvResult<()> {
        if self.options.prompt_cache <= 0 || position < 1 {
            return Ok(());
        }
        if position > ids.len() {
            return Err(ConvError(
                "conversation checkpoint beyond the prompt".into(),
            ));
        }
        if let Some(existing) = self.checks.iter_mut().find(|c| c.ids.len() == position) {
            self.check_clock += 1;
            existing.used = self.check_clock;
            return Ok(());
        }
        let mut c = ConversationCheckpoint {
            ids: ids[..position].to_vec(),
            imgs: images_below(req_imgs, position),
            ..ConversationCheckpoint::default()
        };
        engine.synchronize()?;
        engine.checkpoint_save(&mut c)?;
        self.check_clock += 1;
        c.used = self.check_clock;
        self.checks.push(c);
        while self.checks.len() as i64 > self.options.prompt_cache {
            let stamps: Vec<u64> = self.checks.iter().map(|k| k.used).collect();
            let victim = eviction_victim(&stamps, self.options.prompt_cache);
            self.checks.remove(victim);
        }
        Ok(())
    }

    /// A batched prompt chunk finished and the prompt is read up to `done`:
    /// take the periodic checkpoint when it is due.
    pub fn chunk_done(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        done: usize,
    ) -> ConvResult<()> {
        if self.options.prompt_cache_every > 0 && done as i64 >= self.pp_next_check {
            self.checkpoint_at(engine, ids, req_imgs, done)
                .map_err(|_| ConvError("saving a conversation checkpoint failed".into()))?;
            self.pp_next_check = done as i64 + self.options.prompt_cache_every;
        }
        Ok(())
    }

    /// Bookkeeping after the caller executed one [`PromptAction`] of the
    /// request's prompt plan: the periodic checkpoint after a batched chunk,
    /// and the turn/root checkpoint when the action ends its segment.
    // Used by the Original-path prompt driver (the plan type is crate-private).
    #[allow(dead_code)]
    pub(crate) fn after_prompt_action(
        &mut self,
        engine: &mut dyn SessionEngine,
        ids: &[i32],
        req_imgs: &[ConversationImageKey],
        action: &PromptAction,
    ) -> ConvResult<()> {
        let end = action.first + action.count;
        if matches!(action.path, PromptPath::Batched { .. }) {
            self.chunk_done(engine, ids, req_imgs, end)?;
        }
        if action.checkpoint_after {
            self.checkpoint_at(engine, ids, req_imgs, end)
                .map_err(|_| ConvError("saving a conversation checkpoint failed".into()))?;
        }
        Ok(())
    }

    /// The request is over. `consumed` is what the session now holds: the
    /// prompt read so far, then every committed token. A request stopped
    /// while reading the prompt leaves the session between two chunks, with
    /// nothing to continue from (the checkpoints taken meanwhile are good).
    pub fn finish_request(
        &mut self,
        consumed: Vec<i32>,
        req_imgs: &[ConversationImageKey],
        cancelled: bool,
    ) {
        if !cancelled {
            self.live_imgs = images_below(req_imgs, consumed.len());
            self.live = consumed;
            self.live_ok = self.options.prompt_cache > 0;
        }
    }
}
