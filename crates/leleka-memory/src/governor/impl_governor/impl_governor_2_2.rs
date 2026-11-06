//! Moved out of the parent module by STRA-338: impl Governor (2).

#[allow(unused_imports)]
use super::*;

impl Governor {
    // ---- admission and shedding -------------------------------------------------------------------------------

    /// May this request start? Context first (a request that can never fit is a 400, not a retry), then the pressure level,
    /// then whether its own transient memory would take the host below the hard floor.
    pub fn admit(&self, shape: &RequestShape) -> Admission {
        let c = &self.inner.counters;
        let needed = shape.prompt_tokens.saturating_add(shape.max_new_tokens).saturating_add(8);
        if needed > shape.max_context {
            c.rejected_context.fetch_add(1, Ordering::Relaxed);
            return Admission::Refuse(Refuse {
                status: 400,
                code: "context_length_exceeded",
                message: format!(
                    "the request needs {needed} tokens (prompt {} + up to {} new + 8) but the pinned K/V image holds {} tokens",
                    shape.prompt_tokens, shape.max_new_tokens, shape.max_context
                ),
                retry_after_secs: 0,
            });
        }
        self.ensure_fresh();
        let level = self.level();
        let retry = lock(&self.inner.monitor).retry_after_secs().max(1);
        if level == Level::Reject {
            c.rejected_pressure.fetch_add(1, Ordering::Relaxed);
            return Admission::Refuse(Refuse {
                status: 503,
                code: "memory_pressure",
                message: format!("host memory is under pressure ({}); retry shortly", lock(&self.inner.reason)),
                retry_after_secs: retry,
            });
        }
        // the transient of one request (checkpoint / node state / import staging) must not take the host below the hard floor
        let transient = self.policy().reserve / 4;
        if let Some(available) = self.available_now()
            && available.saturating_sub(transient) < self.policy().hard_floor
        {
            c.rejected_pressure.fetch_add(1, Ordering::Relaxed);
            return Admission::Refuse(Refuse {
                status: 503,
                code: "memory_pressure",
                message: format!(
                    "{} available is within {} of the hard floor {}; retry shortly",
                    gib(available),
                    gib(transient),
                    gib(self.policy().hard_floor)
                ),
                retry_after_secs: retry,
            });
        }
        c.admitted.fetch_add(1, Ordering::Relaxed);
        Admission::Admit
    }

    /// Windows keeps touched mapped pages in the working set, where they count as used. When the host reads below the soft floor, hand them back to
    /// the standby list (at most every 250 ms) and read the host again, so that a dip caused only by trimmable mapped pages never reaches the monitor:
    /// a shed evicts prefix-cache blocks, and live runs showed it firing every few seconds at the floor (laptop 256k session, 2026-10-26: 113 blocks
    /// evicted, the fourth turn re-read 223k tokens in 32 minutes).
    pub(in super::super) fn relieve_working_set(&self, facts: HostFacts) -> HostFacts {
        self.relieve_working_set_below(facts, self.policy().soft_floor)
    }

    /// The available memory after handing the engine's trimmable working-set pages back, for a cache owner that needs `needed` bytes of it
    /// (a prefix-cache checkpoint must leave the admit floor free: a reading of 8.9 GiB against a floor of 9.2 GiB refused a 0.2 GiB checkpoint
    /// that the very next trim would have admitted, because the periodic trim only runs below the soft floor). At most one trim per 250 ms.
    pub fn available_after_relief(&self, needed: u64) -> Option<u64> {
        let facts = self.probe();
        self.relieve_working_set_below(facts, needed).effective_available()
    }

    pub(in super::super) fn relieve_working_set_below(&self, facts: HostFacts, threshold: u64) -> HostFacts {
        if !cfg!(windows) {
            return facts;
        }
        // A/B inside one engine (bring-up): no trim while the file named by LELEKA_NO_TRIM_FILE exists
        static NO_TRIM_FILE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
        if NO_TRIM_FILE
            .get_or_init(|| std::env::var_os("LELEKA_NO_TRIM_FILE").map(std::path::PathBuf::from))
            .as_ref()
            .is_some_and(|f| f.exists())
        {
            return facts;
        }
        let Some(available) = facts.effective_available() else { return facts };
        if available >= threshold {
            return facts;
        }
        let now = self.now_ms();
        let last = self.inner.last_trim_ms.load(Ordering::Acquire);
        if last != NONE && now.saturating_sub(last) < WORKING_SET_TRIM_EVERY.as_millis() as u64 {
            return facts;
        }
        self.inner.last_trim_ms.store(now, Ordering::Release);
        if !crate::winproc::trim_working_set() {
            return facts;
        }
        let after = self.probe();
        let trims = self.inner.trims.fetch_add(1, Ordering::Relaxed) + 1;
        if trims == 1 || now.saturating_sub(self.inner.last_trim_log_ms.load(Ordering::Relaxed)) >= 10_000 {
            self.inner.last_trim_log_ms.store(now, Ordering::Relaxed);
            self.log(&format!(
                "working set trimmed (#{trims}): available {} -> {} MiB",
                available >> 20,
                after.effective_available().unwrap_or(0) >> 20
            ));
        }
        after
    }

    /// What the cache owners must do at this level. The prefix target steps down by a quarter per second while shedding.
    pub fn directive(&self, prefix_used: u64) -> ShedDirective {
        self.ensure_fresh();
        let level = self.level();
        let planned = self.inner.prefix_planned.load(Ordering::Acquire);
        self.inner.prefix_used.store(prefix_used, Ordering::Release);
        match level {
            Level::Normal => {
                self.inner.prefix_target.store(NONE, Ordering::Release);
                ShedDirective { level, prefix_budget: None, drop_conversation: false }
            }
            Level::Shed => {
                let now = self.now_ms();
                let last = self.inner.last_shed_ms.load(Ordering::Acquire);
                let current = self.inner.prefix_target.load(Ordering::Acquire);
                let target = if current == NONE || now.saturating_sub(last) >= 1000 {
                    let base = if current == NONE { prefix_used.min(planned) } else { current.min(prefix_used) };
                    let next = base / 4 * 3;
                    self.inner.prefix_target.store(next, Ordering::Release);
                    self.inner.last_shed_ms.store(now, Ordering::Release);
                    self.inner.counters.shed_steps.fetch_add(1, Ordering::Relaxed);
                    next
                } else {
                    current
                };
                ShedDirective { level, prefix_budget: Some(target), drop_conversation: true }
            }
            Level::Reject => {
                self.inner.prefix_target.store(0, Ordering::Release);
                ShedDirective { level, prefix_budget: Some(0), drop_conversation: true }
            }
        }
    }

    pub fn note_prefix_used(&self, bytes: u64) {
        self.inner.prefix_used.store(bytes, Ordering::Release);
    }
    pub fn note_evicted(&self, bytes: u64) {
        self.inner.counters.evicted_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    // ---- the sealed memfd ---------------------------------------------------------------------------------------

    /// Map the sealed archive, lock it when the limits allow, and keep the mapping for the residency guard.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn guard_archive(&self, fd: std::os::fd::BorrowedFd<'_>, len: u64) -> Result<LockReport, Refusal> {
        self.guard_archive_extents(fd, len, None)
    }
}
