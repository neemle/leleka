//! The JSON status report of `Governor` and the sampler thread that publishes it.
//! Apart from `admission`: observation of the state the other files change.

use super::{
    Counters, Duration, Governor, HostFacts, Inner, Level, Monitor, NONE, Ordering, Policy, SamplerGuard, json, lock,
};

impl Governor {
    // ---- report -----------------------------------------------------------------------------------------------

    pub fn report(&self) -> serde_json::Value {
        let facts = self.probe();
        let monitor = lock(&self.inner.monitor);
        let policy = self.policy();
        let level = self.level();
        json!({
            "version": 1,
            "uptime_ms": self.now_ms(),
            "gate": self.gate_json(level, &monitor, &policy),
            "policy": policy,
            "config": self.config_json(),
            "plan": self.plan(),
            "host": host_json(&facts),
            "process": process_json(&facts),
            "observed": monitor.observed,
            "caches": self.caches_json(),
            "counters": counters_json(&self.inner.counters),
            "archive": self.archive_json(),
            "inventory": self.inventory().to_json(),
            "ledger": self.inner.ledger.to_json(),
            "vram": &*lock(&self.inner.vram),
            "plan_check": self.plan_check_json(),
            "transitions": &*lock(&self.inner.transitions),
        })
    }

    /// The level, why, since when, and the floors it is judged against.
    fn gate_json(&self, level: Level, monitor: &Monitor, policy: &Policy) -> serde_json::Value {
        json!({
            "level": level.as_str(),
            "since_ms": self.inner.since_ms.load(Ordering::Acquire),
            "reason": &*lock(&self.inner.reason),
            "retry_after_secs": if level == Level::Normal { 0 } else { monitor.retry_after_secs() },
            "available_bytes": self.available_cached(),
            "soft_floor_bytes": policy.soft_floor,
            "hard_floor_bytes": policy.hard_floor,
        })
    }

    fn config_json(&self) -> serde_json::Value {
        let cfg = &self.inner.cfg;
        json!({"sample_interval_ms": cfg.sample_interval_ms, "lock_mode": cfg.lock_mode, "heal": cfg.heal})
    }

    fn caches_json(&self) -> serde_json::Value {
        let planned = self.inner.prefix_planned.load(Ordering::Acquire);
        let target = self.inner.prefix_target.load(Ordering::Acquire);
        let shed_target = if target == NONE { serde_json::Value::Null } else { json!(target) };
        let used = self.inner.prefix_used.load(Ordering::Acquire);
        json!({"prefix": {"planned_bytes": planned, "shed_target_bytes": shed_target, "used_bytes": used}})
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn archive_json(&self) -> Option<serde_json::Value> {
        lock(&self.inner.guarded)
            .as_ref()
            .map(|g| json!({"lock": g.report, "residency": g.last, "heal": {"cursor": g.cursor}}))
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    fn archive_json(&self) -> Option<serde_json::Value> {
        None
    }

    /// The error of the startup plan's prediction against what the host really had after the stack opened.
    fn plan_check_json(&self) -> Option<serde_json::Value> {
        lock(&self.inner.post_load).map(|(p, a)| {
            json!({
                "predicted_available_after_fixed": p,
                "actual_available_after_open": a,
                "error_bytes": i128::from(a) - i128::from(p),
            })
        })
    }

    /// Render the report into the cell [`Self::published_report`] reads.
    pub fn publish(&self) {
        if let Ok(text) = serde_json::to_string(&self.report()) {
            *lock(&self.inner.reports.published) = Some(text);
        }
    }

    /// The last report the sampler published (JSON text), for the status surface.
    pub fn published_report(&self) -> Option<String> {
        lock(&self.inner.reports.published).clone()
    }

    // ---- sampler -----------------------------------------------------------------------------------------------

    /// Run `round` every `every` on a named thread until the governor is told to stop. A panic in one round (a
    /// malformed /proc read, a poisoned state) must not end the thread that lifts a pressure level: it is logged.
    fn spawn_rounds(
        &self,
        name: &str,
        every: Duration,
        panicked: &'static str,
        round: fn(&Governor),
    ) -> Option<std::thread::JoinHandle<()>> {
        let me = self.clone();
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while !me.inner.stop.load(Ordering::Acquire) {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| round(&me)));
                    if outcome.is_err() {
                        me.log(panicked);
                    }
                    nap(&me.inner, every);
                }
            })
            .ok()
    }

    /// Start the sampler thread (pressure level and report, every interval) and the residency-guard thread (the smaps
    /// read of the memfd mapping costs up to a second for 55 GB, which must not delay a pressure sample). Both stop
    /// when the guard is dropped.
    pub fn spawn_sampler(&self) -> SamplerGuard {
        self.inner.stop.store(false, Ordering::Release);
        let interval = Duration::from_millis(self.inner.cfg.sample_interval_ms);
        let sampler = self.spawn_rounds(
            "leleka-memory",
            interval,
            "WARNING: the memory sampler round panicked; continuing",
            |g| {
                g.sample_now();
                g.publish();
            },
        );
        let every = Duration::from_millis(self.inner.cfg.residency_every_ms);
        let panicked = "WARNING: the memfd residency round panicked; continuing";
        let guard = self.spawn_rounds("leleka-memory-guard", every, panicked, |g| {
            g.residency_tick();
        });
        SamplerGuard { inner: self.inner.clone(), handles: sampler.into_iter().chain(guard).collect() }
    }
}

/// Sleep up to `total` in steps of 50 ms, returning early once the governor is told to stop.
fn nap(inner: &Inner, total: Duration) {
    let mut slept = Duration::ZERO;
    while slept < total && !inner.stop.load(Ordering::Acquire) {
        let step = Duration::from_millis(50).min(total - slept);
        std::thread::sleep(step);
        slept += step;
    }
}

fn host_json(facts: &HostFacts) -> serde_json::Value {
    json!({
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
    })
}

fn process_json(facts: &HostFacts) -> serde_json::Value {
    json!({
        "rss": facts.status.vm_rss, "swap": facts.status.vm_swap, "pinned": facts.status.vm_pin,
        "locked": facts.status.vm_lck, "threads": facts.status.threads, "fds": facts.open_fds,
    })
}

fn counters_json(c: &Counters) -> serde_json::Value {
    json!({
        "admitted": c.admitted.load(Ordering::Relaxed),
        "rejected_memory_pressure": c.rejected_pressure.load(Ordering::Relaxed),
        "rejected_context": c.rejected_context.load(Ordering::Relaxed),
        "shed_steps": c.shed_steps.load(Ordering::Relaxed),
        "evicted_bytes": c.evicted_bytes.load(Ordering::Relaxed),
        "samples": c.samples.load(Ordering::Relaxed),
        "level_changes": c.level_changes.load(Ordering::Relaxed),
        "heal_bytes": c.heal_bytes.load(Ordering::Relaxed),
        "heal_runs": c.heal_runs.load(Ordering::Relaxed),
    })
}
