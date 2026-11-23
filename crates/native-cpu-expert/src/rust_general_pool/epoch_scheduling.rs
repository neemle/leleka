//! `Shared` of the general pool: publishing a job epoch, claiming work, draining, the worker loop and the waits.
//! Apart from `exec`, which runs one job.

use super::{Duration, Instant, Ordering, RELEASE_GPU_WAITS, Shared, now_ms};

impl Shared {
    pub(super) fn publish(&self) {
        self.epoch.0.fetch_add(1, Ordering::SeqCst);
        if self.sleepers.0.load(Ordering::SeqCst) != 0 {
            let _lk = self.sleep_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.sleep_cv.notify_all();
        }
    }
    pub(super) fn claim(&self, e: u32) -> Option<usize> {
        let mut h = self.head.0.load(Ordering::Acquire);
        loop {
            if (h >> 32) as u32 != e {
                return None;
            }
            if h & 0xffff >= (h >> 16) & 0xffff {
                return None;
            }
            match self.head.0.compare_exchange_weak(h, h + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some((h & 0xffff) as usize),
                Err(next) => h = next,
            }
        }
    }
    pub(super) fn state(&self, id: usize, s: i32) {
        if id < self.n {
            self.states[id].store(s, Ordering::Relaxed);
        } else {
            self.host.store(s, Ordering::Relaxed);
            self.host_ms.store(now_ms(), Ordering::Relaxed);
        }
    }
    pub(super) fn drain(&self, e: u32, id: usize) {
        while let Some(i) = self.claim(e) {
            self.state(id, i as i32);
            // SAFETY: claim(e) granted exclusive task `i` of the published epoch; `id` is this thread's own scratch
            // index (worker index, or `n` for the host).
            unsafe {
                self.execute(i, id);
            }
            self.done.0.fetch_add(1, Ordering::Release);
        }
    }
    pub(super) fn worker(&self, id: usize, core: i32) {
        super::super::rust_platform::pin(core);
        let mut seen = 0;
        self.parked.0.fetch_add(1, Ordering::AcqRel);
        loop {
            if !self.await_epoch(id, seen) || self.stop.0.load(Ordering::Acquire) {
                return;
            }
            seen = self.epoch.0.load(Ordering::Acquire);
            self.parked.0.fetch_sub(1, Ordering::AcqRel);
            self.state(id, -3);
            self.drain(seen, id);
            self.state(id, -1);
            self.parked.0.fetch_add(1, Ordering::AcqRel);
        }
    }
    /// Spin (then sleep) until the epoch moves past `seen`; false when the pool is stopping.
    fn await_epoch(&self, id: usize, seen: u32) -> bool {
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let at = Instant::now();
        let mut spins = 0u32;
        while self.epoch.0.load(Ordering::Acquire) == seen {
            if self.stop.0.load(Ordering::Relaxed) {
                return false;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 1023 != 0 || at.elapsed() < self.spin {
                continue;
            }
            self.sleep_until_epoch(id, seen);
        }
        true
    }
    fn sleep_until_epoch(&self, id: usize, seen: u32) {
        let mut lk = self.sleep_mu.lock().unwrap_or_else(|p| p.into_inner());
        self.state(id, -2);
        self.sleepers.0.fetch_add(1, Ordering::SeqCst);
        while self.epoch.0.load(Ordering::SeqCst) == seen && !self.stop.0.load(Ordering::Relaxed) {
            lk = self.sleep_cv.wait(lk).unwrap_or_else(|p| p.into_inner());
        }
        self.sleepers.0.fetch_sub(1, Ordering::Relaxed);
        self.state(id, -1);
    }
    pub(super) fn stall(&self, what: &str) -> ! {
        eprintln!("strata: the CPU expert pool stalled {what}");
        if let Some(f) = RELEASE_GPU_WAITS.get() {
            f();
        }
        std::process::abort()
    }
    pub(super) fn wait_parked(&self) {
        self.state(self.n, -11);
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
                self.stall("waiting for workers to park");
            }
        }
    }
}
