//! Moved out of the parent module by STRA-338: impl Shared, fn tasks_per_thread.

#[allow(unused_imports)]
use super::*;

impl Shared {
    pub(super) fn publish(&self) {
        self.epoch.0.fetch_add(1, Ordering::SeqCst);
        if self.sleepers.0.load(Ordering::SeqCst) != 0 {
            let _lock = self.sleep_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.sleep_cv.notify_all();
        }
    }
    /// Opens a phase of `tasks` tasks: resets `done`, tags `head` with the next epoch, wakes the workers; returns the
    /// epoch.
    pub(super) fn open_epoch(&self, tasks: usize) -> u32 {
        self.done.0.store(0, Ordering::Relaxed);
        let e = self.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
        self.head.0.store(((e as u64) << 32) | ((tasks as u64) << 16), Ordering::Release);
        self.publish();
        e
    }
    pub(super) fn claim(&self, epoch: u32) -> Option<usize> {
        let mut h = self.head.0.load(Ordering::Acquire);
        loop {
            if (h >> 32) as u32 != epoch {
                return None;
            }
            let n = ((h >> 16) & 0xffff) as usize;
            let i = (h & 0xffff) as usize;
            if i >= n {
                return None;
            }
            match self.head.0.compare_exchange_weak(h, h + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(i),
                Err(next) => h = next,
            }
        }
    }
    pub(super) fn drain(&self, epoch: u32) {
        while let Some(i) = self.claim(epoch) {
            // SAFETY: admission covers whole immutable blobs and output rows. The claim
            // uniquely owns [g0,g1); batch remains alive through done+parked barriers.
            unsafe {
                self.execute(i);
            }
            self.done.0.fetch_add(1, Ordering::Release);
        }
    }
    pub(super) fn worker(&self, core: i32) {
        super::super::rust_platform::pin(core);
        let mut seen = 0u32;
        self.parked.0.fetch_add(1, Ordering::AcqRel);
        while self.await_epoch(seen) {
            if self.stop.0.load(Ordering::Acquire) {
                return;
            }
            seen = self.epoch.0.load(Ordering::Acquire);
            self.parked.0.fetch_sub(1, Ordering::AcqRel);
            self.drain(seen);
            self.parked.0.fetch_add(1, Ordering::AcqRel);
        }
    }
    /// Spins, then sleeps on the condvar, until the epoch moves past `seen`; `false` when the pool was told to stop.
    fn await_epoch(&self, seen: u32) -> bool {
        let parked_at = Instant::now();
        let mut spins = 0u32;
        while self.epoch.0.load(Ordering::Acquire) == seen {
            if self.stop.0.load(Ordering::Relaxed) {
                return false;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 1023 != 0 || parked_at.elapsed() < self.spin {
                continue;
            }
            self.sleep_until_epoch(seen);
        }
        true
    }
    /// The slow wait of a worker that spun past `spin`: counted as a sleeper, woken by `publish` or by `stop`.
    fn sleep_until_epoch(&self, seen: u32) {
        let mut lock = self.sleep_mu.lock().unwrap_or_else(|p| p.into_inner());
        self.sleepers.0.fetch_add(1, Ordering::SeqCst);
        while self.epoch.0.load(Ordering::SeqCst) == seen && !self.stop.0.load(Ordering::Relaxed) {
            lock = self.sleep_cv.wait(lock).unwrap_or_else(|p| p.into_inner());
        }
        self.sleepers.0.fetch_sub(1, Ordering::Relaxed);
    }
    pub(super) fn wait_parked(&self) {
        let mut spins = 0u32;
        let mut t = Instant::now();
        while self.parked.0.load(Ordering::Acquire) != self.n as u32 {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 1023 != 0 {
                continue;
            }
            if spins == 1024 {
                t = Instant::now();
            } else if t.elapsed() > Duration::from_secs(60) {
                eprintln!("strata: the CPU expert pool stalled waiting for workers to park");
                std::process::abort();
            }
        }
    }
    pub(super) fn wait_done(&self, n: usize) {
        let mut spins = 0u32;
        let mut seen = 0u32;
        let mut t = Instant::now();
        loop {
            let d = self.done.0.load(Ordering::Acquire);
            if d >= n as u32 {
                return;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 1023 != 0 {
                continue;
            }
            if spins == 1024 || d != seen {
                t = Instant::now();
                seen = d;
            } else if t.elapsed() > Duration::from_secs(60) {
                eprintln!("strata: the CPU expert pool stalled waiting for jobs");
                std::process::abort();
            }
        }
    }
}
/// Tasks per participating thread in a phase (pool.cpp `phase_tasks`: 3). `LELEKA_POOL_TASKS_PER_THREAD` (1..=16) is
/// an A/B knob: every row is computed by the same code whatever task holds it, so the output does not depend on it.
pub(super) fn tasks_per_thread() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LELEKA_POOL_TASKS_PER_THREAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| (1..=16).contains(v))
            .unwrap_or(3)
    })
}
