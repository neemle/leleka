//! Moved out of the parent module by STRA-338: impl ConversationManager.

#[allow(unused_imports)]
use super::*;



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
    pub(in super::super) fn park_current(&mut self, engine: &mut dyn SessionEngine, held: usize) -> ConvResult<()> {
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
}
