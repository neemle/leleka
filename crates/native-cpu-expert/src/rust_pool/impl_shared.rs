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
    /// # Safety
    /// The caller holds a successful epoch-tagged claim of task `i` (so `batch` is published and immutable, and every
    /// gate/up/down/activation/output pointer in `batch.jobs[..count]` is live until the done+parked barriers). Task `i` owns
    /// the row interval `[rows*i/tasks, rows*(i+1)/tasks)`; `rows == count*per` so `at/per < count` for every row.
    pub(super) unsafe fn execute(&self, i: usize) {
        unsafe {
            let b = &*self.batch.get();
            let per = match b.mode {
                5 => FF,
                6 => H,
                _ => 2 * FF + H,
            };
            let mut at = b.rows * i / b.tasks;
            let end = b.rows * (i + 1) / b.tasks;
            while at < end {
                let e = at / per;
                debug_assert!(e < b.count);
                let r0 = at % per;
                let r1 = per.min(r0 + end - at);
                let j = b.jobs[e];
                let nr = j.rows as usize;
                let f = b.format;
                let gate = std::slice::from_raw_parts(j.gate, f.up_off);
                let up = std::slice::from_raw_parts(j.up, f.up_off);
                let down = std::slice::from_raw_parts(j.down, f.bytes - f.down_off);
                let slot = self.split[e].get();
                let mut g = [0.0f32; MAX_ROWS];
                let mut u = [0.0f32; MAX_ROWS];
                if b.mode == 7 {
                    // Prefault: read the first and the last byte of every encoded row (rows are contiguous, so every page).
                    for r in r0..r1 {
                        let row = if r < FF {
                            &gate[r * f.gu_row..(r + 1) * f.gu_row]
                        } else if r < 2 * FF {
                            &up[(r - FF) * f.gu_row..(r - FF + 1) * f.gu_row]
                        } else {
                            &down[(r - 2 * FF) * f.down_row..(r - 2 * FF + 1) * f.down_row]
                        };
                        std::ptr::read_volatile(row.as_ptr());
                        std::ptr::read_volatile(row.as_ptr().add(row.len() - 1));
                    }
                } else if b.mode == 5 {
                    for r in r0..r1 {
                        let gr = &gate[r * f.gu_row..(r + 1) * f.gu_row];
                        let ur = &up[r * f.gu_row..(r + 1) * f.gu_row];
                        if f.gu == 42 {
                            let mut aa = [&*j.act[0]; MAX_ROWS];
                            for t in 0..nr {
                                aa[t] = &*j.act[t];
                            }
                            if dispatch().avx512 {
                                super::super::rust_q2::dot512(gr, &aa[..nr], &mut g[..nr]);
                                super::super::rust_q2::dot512(ur, &aa[..nr], &mut u[..nr]);
                            } else {
                                super::super::rust_q2::dot256(gr, &aa[..nr], &mut g[..nr]);
                                super::super::rust_q2::dot256(ur, &aa[..nr], &mut u[..nr]);
                            }
                        } else {
                            let mut yy = [(&*j.nact[0].cast::<NativeAct>()).q.as_slice(); MAX_ROWS];
                            for t in 0..nr {
                                yy[t] = (&*j.nact[t].cast::<NativeAct>()).q.as_slice();
                            }
                            let d = dispatch();
                            if (nr as i32) >= d.mt_min && matches!(f.gu, 16 | 17 | 18 | 21 | 22) && d.iq512 {
                                super::super::rust_iq::dot_multi512(f.gu, gr, &yy[..nr], &mut g[..nr]);
                                super::super::rust_iq::dot_multi512(f.gu, ur, &yy[..nr], &mut u[..nr]);
                            } else if (nr as i32) >= d.mt_min
                                && (matches!(f.gu, 16 | 17 | 18 | 21 | 22) || f.gu == 23 && !d.avx512)
                                && d.iq256
                            {
                                super::super::rust_iq::dot_multi256(f.gu, gr, &yy[..nr], &mut g[..nr]);
                                super::super::rust_iq::dot_multi256(f.gu, ur, &yy[..nr], &mut u[..nr]);
                            } else {
                                for t in 0..nr {
                                    g[t] = super::super::rust_iq::dot_single(f.gu, gr, yy[t]);
                                    u[t] = super::super::rust_iq::dot_single(f.gu, ur, yy[t]);
                                }
                            }
                        }
                        let dst = std::ptr::addr_of_mut!((*slot).ff).cast::<f32>();
                        for t in 0..nr {
                            dst.add(t * FF + r).write(silu(g[t], u[t]));
                        }
                    }
                } else {
                    for r in r0..r1 {
                        let row = &down[r * f.down_row..(r + 1) * f.down_row];
                        if f.down == 42 {
                            let base = std::ptr::addr_of!((*slot).a2).cast::<ActQ>();
                            let mut aa = [&*base; MAX_ROWS];
                            for t in 0..nr {
                                aa[t] = &*base.add(t);
                            }
                            if dispatch().avx512 {
                                super::super::rust_q2::dot512(row, &aa[..nr], &mut g[..nr]);
                            } else {
                                super::super::rust_q2::dot256(row, &aa[..nr], &mut g[..nr]);
                            }
                        } else {
                            let base = std::ptr::addr_of!((*slot).hq).cast::<super::super::rust_types::NativeHidden>();
                            let empty: &[super::super::rust_types::Q8Zero] = &[];
                            let mut yy = [empty; MAX_ROWS];
                            for t in 0..nr {
                                yy[t] = &(*base.add(t)).q;
                            }
                            let d = dispatch();
                            let single = (nr as i32) < d.mt_min || !d.iq4nl;
                            super::super::rust_iq::iq4nl(row, &yy[..nr], &mut g[..nr], single);
                        }
                        for t in 0..nr {
                            j.output[t].add(r).write(g[t]);
                        }
                    }
                }
                at += r1 - r0;
            }
        }
    }
    pub(super) fn worker(&self, core: i32) {
        super::super::rust_platform::pin(core);
        let mut seen = 0u32;
        self.parked.0.fetch_add(1, Ordering::AcqRel);
        loop {
            let parked_at = Instant::now();
            let mut spins = 0u32;
            while self.epoch.0.load(Ordering::Acquire) == seen {
                if self.stop.0.load(Ordering::Relaxed) {
                    return;
                }
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins & 1023 != 0 || parked_at.elapsed() < self.spin {
                    continue;
                }
                let mut lock = self.sleep_mu.lock().unwrap_or_else(|p| p.into_inner());
                self.sleepers.0.fetch_add(1, Ordering::SeqCst);
                while self.epoch.0.load(Ordering::SeqCst) == seen && !self.stop.0.load(Ordering::Relaxed) {
                    lock = self.sleep_cv.wait(lock).unwrap_or_else(|p| p.into_inner());
                }
                self.sleepers.0.fetch_sub(1, Ordering::Relaxed);
            }
            if self.stop.0.load(Ordering::Acquire) {
                return;
            }
            seen = self.epoch.0.load(Ordering::Acquire);
            self.parked.0.fetch_sub(1, Ordering::AcqRel);
            self.drain(seen);
            self.parked.0.fetch_add(1, Ordering::AcqRel);
        }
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
/// Tasks per participating thread in a phase (pool.cpp `phase_tasks`: 3). `LELEKA_POOL_TASKS_PER_THREAD` (1..=16) is an A/B knob: every row is
/// computed by the same code whatever task holds it, so the output does not depend on it.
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
