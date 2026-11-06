//! Moved out of the parent module by STRA-338: impl Governor (4).

#[allow(unused_imports)]
use super::*;

impl Governor {
    // ---- report -----------------------------------------------------------------------------------------------

    pub fn report(&self) -> serde_json::Value {
        let facts = self.probe();
        let monitor = lock(&self.inner.monitor);
        let policy = self.policy();
        let level = self.level();
        let c = &self.inner.counters;
        let planned = self.inner.prefix_planned.load(Ordering::Acquire);
        let target = self.inner.prefix_target.load(Ordering::Acquire);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let archive = lock(&self.inner.guarded)
            .as_ref()
            .map(|g| json!({"lock": g.report, "residency": g.last, "heal": {"cursor": g.cursor}}));
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let archive: Option<serde_json::Value> = None;
        json!({
            "version": 1,
            "uptime_ms": self.now_ms(),
            "gate": {
                "level": level.as_str(),
                "since_ms": self.inner.since_ms.load(Ordering::Acquire),
                "reason": &*lock(&self.inner.reason),
                "retry_after_secs": if level == Level::Normal { 0 } else { monitor.retry_after_secs() },
                "available_bytes": self.available_cached(),
                "soft_floor_bytes": policy.soft_floor,
                "hard_floor_bytes": policy.hard_floor,
            },
            "policy": policy,
            "config": {"sample_interval_ms": self.inner.cfg.sample_interval_ms, "lock_mode": self.inner.cfg.lock_mode, "heal": self.inner.cfg.heal},
            "plan": self.plan(),
            "host": {
                "mem_total": facts.meminfo.mem_total,
                "mem_available": facts.meminfo.mem_available,
                "effective_available": facts.effective_available(),
                "swap_total": facts.meminfo.swap_total,
                "swap_free": facts.meminfo.swap_free,
                "shmem": facts.meminfo.shmem,
                "mlocked": facts.meminfo.mlocked,
                "cgroup": facts.cgroup,
                "psi": facts.psi,
                "memlock": facts.memlock,
                "wsl": facts.wsl,
                "kernel": facts.kernel,
            },
            "process": {
                "rss": facts.status.vm_rss, "swap": facts.status.vm_swap, "pinned": facts.status.vm_pin, "locked": facts.status.vm_lck,
                "threads": facts.status.threads, "fds": facts.open_fds,
            },
            "observed": monitor.observed,
            "caches": {
                "prefix": {"planned_bytes": planned, "shed_target_bytes": if target == NONE { serde_json::Value::Null } else { json!(target) }, "used_bytes": self.inner.prefix_used.load(Ordering::Acquire)},
            },
            "counters": {
                "admitted": c.admitted.load(Ordering::Relaxed),
                "rejected_memory_pressure": c.rejected_pressure.load(Ordering::Relaxed),
                "rejected_context": c.rejected_context.load(Ordering::Relaxed),
                "shed_steps": c.shed_steps.load(Ordering::Relaxed),
                "evicted_bytes": c.evicted_bytes.load(Ordering::Relaxed),
                "samples": c.samples.load(Ordering::Relaxed),
                "level_changes": c.level_changes.load(Ordering::Relaxed),
                "heal_bytes": c.heal_bytes.load(Ordering::Relaxed),
                "heal_runs": c.heal_runs.load(Ordering::Relaxed),
            },
            "archive": archive,
            "inventory": self.inventory().to_json(),
            "ledger": self.inner.ledger.to_json(),
            "vram": &*lock(&self.inner.vram),
            "plan_check": lock(&self.inner.post_load).map(|(p, a)| json!({"predicted_available_after_fixed": p, "actual_available_after_open": a, "error_bytes": i128::from(a) - i128::from(p)})),
            "transitions": &*lock(&self.inner.transitions),
        })
    }

    /// Render the report into the cell [`published_report`] reads.
    pub fn publish(&self) {
        if let Ok(text) = serde_json::to_string(&self.report()) {
            *PUBLISHED.lock().unwrap_or_else(|p| p.into_inner()) = Some(text);
        }
    }

    // ---- sampler -----------------------------------------------------------------------------------------------

    /// Start the sampler thread (pressure level and report, every interval) and the residency-guard thread (the smaps read of
    /// the memfd mapping costs up to a second for 55 GB, which must not delay a pressure sample). Both stop when the guard is
    /// dropped.
    pub fn spawn_sampler(&self) -> SamplerGuard {
        fn nap(inner: &Inner, total: Duration) {
            let mut slept = Duration::ZERO;
            while slept < total && !inner.stop.load(Ordering::Acquire) {
                let step = Duration::from_millis(50).min(total - slept);
                std::thread::sleep(step);
                slept += step;
            }
        }
        self.inner.stop.store(false, Ordering::Release);
        let me = self.clone();
        let sampler = std::thread::Builder::new()
            .name("leleka-memory".into())
            .spawn(move || {
                let interval = Duration::from_millis(me.inner.cfg.sample_interval_ms);
                while !me.inner.stop.load(Ordering::Acquire) {
                    // a panic in one round (a malformed /proc read, a poisoned state) must not end the thread that lifts a pressure level
                    let round = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        me.sample_now();
                        me.publish();
                    }));
                    if round.is_err() {
                        me.log("WARNING: the memory sampler round panicked; continuing");
                    }
                    nap(&me.inner, interval);
                }
            })
            .ok();
        let me = self.clone();
        let guard = std::thread::Builder::new()
            .name("leleka-memory-guard".into())
            .spawn(move || {
                let every = Duration::from_millis(me.inner.cfg.residency_every_ms);
                while !me.inner.stop.load(Ordering::Acquire) {
                    let round = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| me.residency_tick()));
                    if round.is_err() {
                        me.log("WARNING: the memfd residency round panicked; continuing");
                    }
                    nap(&me.inner, every);
                }
            })
            .ok();
        SamplerGuard { inner: self.inner.clone(), handles: sampler.into_iter().chain(guard).collect() }
    }
}
