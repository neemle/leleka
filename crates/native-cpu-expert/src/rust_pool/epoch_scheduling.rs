//! `Shared` of the native pool: publishing a job epoch, claiming work, draining, the worker loop and the waits.
//! Apart from `exec`, which runs one job.

use super::{Duration, Instant, Ordering, Shared, trace};

/// The clock of the park/stall deadlines (one site for the three waits).
fn stall_clock() -> Instant {
    // Measurement timer, not decision logic (instant-now exception in architecture.json).
    Instant::now()
}

impl Shared {
    pub(super) fn publish(&self) {
        self.epoch.0.fetch_add(1, Ordering::SeqCst);
        if self.sleepers.0.load(Ordering::SeqCst) != 0 {
            let _lock = self.sleep_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.sleep_cv.notify_all();
        }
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
    /// Drain the phase of `epoch`; `slot` names this thread in the trace (workers 0..n, the host n).
    pub(super) fn drain(&self, epoch: u32, slot: usize) {
        while let Some(i) = self.claim(epoch) {
            let t0 = self.tr.as_ref().map(trace::TraceState::clock);
            // SAFETY: admission covers whole immutable blobs and output rows. The claim
            // uniquely owns [g0,g1); batch remains alive through done+parked barriers.
            unsafe {
                self.execute(i);
            }
            if let (Some(tr), Some(t0)) = (&self.tr, t0) {
                tr.task_done(slot, i, t0);
            }
            self.done.0.fetch_add(1, Ordering::Release);
        }
    }
    pub(super) fn worker(&self, core: i32, slot: usize) {
        super::super::rust_platform::pin(core);
        let mut seen = 0u32;
        self.parked.0.fetch_add(1, Ordering::AcqRel);
        loop {
            if !self.await_epoch(seen) || self.stop.0.load(Ordering::Acquire) {
                return;
            }
            seen = self.epoch.0.load(Ordering::Acquire);
            self.parked.0.fetch_sub(1, Ordering::AcqRel);
            self.drain(seen, slot);
            self.parked.0.fetch_add(1, Ordering::AcqRel);
        }
    }
    /// Spin (then sleep) until the epoch moves past `seen`; false when the pool is stopping.
    fn await_epoch(&self, seen: u32) -> bool {
        let parked_at = stall_clock();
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
        let mut t = stall_clock();
        while self.parked.0.load(Ordering::Acquire) != self.n as u32 {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 1023 != 0 {
                continue;
            }
            if spins == 1024 {
                t = stall_clock();
            } else if t.elapsed() > Duration::from_secs(60) {
                eprintln!("strata: the CPU expert pool stalled waiting for workers to park");
                std::process::abort();
            }
        }
    }
    pub(super) fn wait_done(&self, n: usize) {
        let mut spins = 0u32;
        let mut seen = 0u32;
        let mut t = stall_clock();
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
                t = stall_clock();
                seen = d;
            } else if t.elapsed() > Duration::from_secs(60) {
                eprintln!("strata: the CPU expert pool stalled waiting for jobs");
                std::process::abort();
            }
        }
    }
}
/// Tasks per participating thread in a phase (pool.cpp `phase_tasks`: 3). `LELEKA_POOL_TASKS_PER_THREAD` (1..=16) is an
/// A/B knob: every row is computed by the same code whatever task holds it, so the output does not depend on it.
pub(super) fn tasks_per_thread() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        crate::settings::var("LELEKA_POOL_TASKS_PER_THREAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| (1..=16).contains(v))
            .unwrap_or(3)
    })
}
