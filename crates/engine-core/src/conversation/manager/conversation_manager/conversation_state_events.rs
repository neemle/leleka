//! The state half of `ConversationManager`: construction, read-only views of the live tokens, checkpoints and cache,
//! the event log, invalidation, and the parking of the current session (size estimate, making room, capture, store).

use super::{
    CheckpointKey, ConvResult, ConversationCache, ConversationCheckpoint, ConversationKvReuse, ConversationManager,
    ConversationOptions, ConversationView, SavedConversation, SessionEngine, is_allocation, memory_admit,
};

impl ConversationManager {
    pub fn new(options: ConversationOptions) -> Self {
        let budget = if options.prompt_cache > 0 { options.conversation_cache_bytes } else { 0 };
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

    /// Note that parking was skipped, and why.
    fn skip_parking(&mut self, why: &str) {
        self.events.push(format!("conversation cache: skip parking ({why})"));
    }

    /// The bytes a park of the live conversation needs, and the retained K/V it can reuse; `None` (parking skipped)
    /// when the engine cannot size it. A retained K/V the engine cannot reuse is dropped.
    fn estimate_park(&mut self, engine: &mut (impl SessionEngine + ?Sized)) -> Option<(usize, ConversationKvReuse)> {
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
                self.events.push(format!("conversation cache: skip parking ({e})"));
                return None;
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
        Some((estimate, reuse))
    }

    /// Drop the superseded copies of this conversation, then make room for `estimate` bytes. False (parking skipped)
    /// when it does not fit the budget.
    ///
    /// A park carrying its own retained K/V replaces memory the cache already held, so capacity is make_room's call:
    /// the with-reuse estimate must stay uncapped, because put() charges that same true size and a capped figure
    /// would under-evict and overfill the budget. #342: before make_room evicts oldest-first, the copies of this
    /// conversation a turn back go.
    fn make_room_for_park(&mut self, estimate: usize, held: usize) -> bool {
        let keys: Vec<CheckpointKey<'_>> =
            self.checks.iter().map(|c| CheckpointKey { ids: &c.ids, imgs: &c.imgs }).collect();
        let dropped = self.cache.drop_superseded(&self.live, &self.live_imgs, &keys, self.cvec_cached);
        if dropped != 0 {
            self.events.push(format!(
                "conversation cache: dropped {dropped} superseded cop{} of this conversation; parked={}",
                if dropped == 1 { "y" } else { "ies" },
                self.cache.size()
            ));
        }
        if self.cache.make_room(estimate, held) {
            return true;
        }
        self.skip_parking(&format!("snapshot {} MiB exceeds available budget", estimate >> 20));
        false
    }

    /// Capture the live conversation. `None` (parking skipped) when the allocation fails: the active state has not
    /// been touched, so normal prompt processing continues rather than killing a serving process. The bytes of
    /// retained K/V the capture reused come with the image.
    fn capture_for_park(
        &mut self,
        engine: &mut (impl SessionEngine + ?Sized),
        reuse: ConversationKvReuse,
    ) -> ConvResult<Option<(SavedConversation, usize)>> {
        let view = ConversationView {
            ids: &self.live,
            images: &self.live_imgs,
            checkpoints: &self.checks,
            cvec: self.cvec_cached,
        };
        let mut reused_bytes = 0usize;
        match engine.snapshot_save(&view, reuse, &mut reused_bytes) {
            Ok(image) => Ok(Some((image, reused_bytes))),
            Err(e) if is_allocation(&e) => {
                self.events.push("conversation cache: allocation failed; skip parking".into());
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// Put the captured `image` into the cache and note the result.
    fn store_parked(&mut self, image: SavedConversation, held: usize, reused_bytes: usize) {
        let snapshot_bytes = image.bytes();
        let tokens = self.live.len();
        let stored = self.cache.put(image, held).is_ok();
        self.events.push(format!(
            "conversation cache: {} {tokens} tokens; parked={} bytes={} evictions={} snapshot_bytes={snapshot_bytes} \
             reused_kv_bytes={reused_bytes}",
            if stored { "parked" } else { "skipped" },
            self.cache.size(),
            self.cache.bytes(),
            self.cache.evictions(),
        ));
    }

    /// Save only on a switch/rewind, not on each continuing request. `held` is
    /// an incoming image that is still alive during the exchange. Anything
    /// recoverable (nothing to park, no room, no RAM, allocation failure)
    /// skips parking and returns `Ok`; a device failure is fatal.
    pub(in super::super) fn park_current<E: SessionEngine + ?Sized>(
        &mut self,
        engine: &mut E,
        held: usize,
    ) -> ConvResult<()> {
        if !self.cache.enabled() || !self.live_ok || self.live.is_empty() {
            return Ok(());
        }
        let Some((estimate, reuse)) = self.estimate_park(engine) else { return Ok(()) };
        if !self.make_room_for_park(estimate, held) {
            return Ok(());
        }
        let floor = self.options.conversation_cache_min_free_bytes;
        let additional = estimate.saturating_sub(reuse.bytes());
        if !memory_admit(engine.available_memory(), additional as u64, floor) {
            let (need, floor_mib) = (additional >> 20, floor >> 20);
            self.skip_parking(&format!(
                "physical RAM admission; need {need} MiB plus {floor_mib} MiB floor, or telemetry unavailable"
            ));
            return Ok(());
        }
        let Some((image, reused_bytes)) = self.capture_for_park(engine, reuse)? else { return Ok(()) };
        if !memory_admit(engine.available_memory(), 0, floor) {
            self.skip_parking("physical RAM floor after capture, or telemetry unavailable");
            return Ok(());
        }
        self.store_parked(image, held, reused_bytes);
        Ok(())
    }
}
