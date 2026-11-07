//! Moved out of the parent module by STRA-338: impl Shared.

#[allow(unused_imports)]
use super::*;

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
            self.state(id, i as i32); /* SAFETY: claim(e) granted exclusive task `i` of the published epoch; `id` is this thread's own scratch index (worker index, or `n` for the host). */
            unsafe {
                self.execute(i, id);
            }
            self.done.0.fetch_add(1, Ordering::Release);
        }
    }
    /// # Safety
    /// The caller holds a successful epoch-tagged claim of task `i` (or is the host running the single-worker path with all
    /// workers parked) and `id` is its exclusive scratch index. `batch.jobs[..]` pointers are live until the done+parked
    /// barriers. Modes 1/2 are only reached with `nt == 1` jobs; modes 0/3..6 bound `nt <= 8` and rows by FF/H.
    pub(super) unsafe fn execute(&self, i: usize, id: usize) {
        unsafe {
            let b = &*self.batch.get();
            if b.mode == 0 {
                let j = b.jobs[i];
                let a = &*j.a[0];
                let out = std::slice::from_raw_parts_mut(j.out[0], H);
                super::super::rust_legacy::whole_single(
                    std::slice::from_raw_parts(j.blob, j.len),
                    a,
                    out,
                    &mut *self.scratch[id].get(),
                );
                return;
            }
            let per = if b.mode == 1 || b.mode == 3 || b.mode == 5 { FF } else { H };
            let (mut at, end) = if b.mode <= 2 {
                let e = i / b.parts;
                let p = i % b.parts;
                (e * per + per * p / b.parts, e * per + per * (p + 1) / b.parts)
            } else {
                (b.rows * i / b.tasks, b.rows * (i + 1) / b.tasks)
            };
            while at < end {
                let e = at / per;
                let r0 = at % per;
                let r1 = per.min(r0 + end - at);
                let j = b.jobs[e];
                let s = self.split[e].get();
                let (ff_ptr, a2_ptr) = if b.mode <= 2 {
                    let z = self.single[e].get();
                    (std::ptr::addr_of_mut!((*z).ff).cast::<f32>(), std::ptr::addr_of!((*z).a2))
                } else {
                    (
                        std::ptr::addr_of_mut!((*s).ff).cast::<f32>(),
                        std::ptr::addr_of!((*s).a2).cast::<PlanarActivation>(),
                    )
                };
                let blob = std::slice::from_raw_parts(j.blob, j.len);
                let n = j.nt;
                if b.mode <= 4 {
                    let a0 = if b.mode == 1 || b.mode == 3 { j.a[0] } else { a2_ptr };
                    let mut a = [&*a0; 8];
                    for t in 0..n {
                        a[t] = if b.mode == 1 || b.mode == 3 { &*j.a[t] } else { &*a2_ptr.add(t) };
                    }
                    if b.mode == 1 || b.mode == 3 {
                        super::super::rust_legacy::gate_each(blob, &a[..n], r0, r1, |t, r, v| {
                            ff_ptr.add(t * FF + r).write(v)
                        });
                    } else {
                        super::super::rust_legacy::down_each(blob, &a[..n], r0, r1, |t, r, v| j.out[t].add(r).write(v));
                    }
                } else {
                    let f = b.format.as_ref().unwrap();
                    let mut g = [0.0; 8];
                    let mut u = g;
                    for r in r0..r1 {
                        let (kind, offset, stride, width) =
                            if b.mode == 5 { (f.gu, 0, f.gu_row, H) } else { (f.down, f.down_offset, f.down_row, FF) };
                        let row = &blob[offset + r * stride..offset + (r + 1) * stride];
                        if kind.original_id() == 42 {
                            let a0 = if b.mode == 5 { &(*j.a[0]).0 } else { &(*a2_ptr).0 };
                            let mut a = [a0; 8];
                            for t in 0..n {
                                a[t] = if b.mode == 5 { &(*j.a[t]).0 } else { &(*a2_ptr.add(t)).0 };
                            }
                            if super::super::rust_simd::dispatch().avx512 {
                                super::super::rust_q2::dot512(row, &a[..n], &mut g[..n]);
                            } else {
                                super::super::rust_q2::dot256(row, &a[..n], &mut g[..n]);
                            }
                            if b.mode == 5 {
                                let ur = &blob[f.up_offset + r * stride..f.up_offset + (r + 1) * stride];
                                if super::super::rust_simd::dispatch().avx512 {
                                    super::super::rust_q2::dot512(ur, &a[..n], &mut u[..n]);
                                } else {
                                    super::super::rust_q2::dot256(ur, &a[..n], &mut u[..n]);
                                }
                            }
                        } else if b.mode == 5 {
                            let mut a = [&*j.na[0]; 8];
                            for t in 0..n {
                                a[t] = &*j.na[t];
                            }
                            super::super::rust_native_general::group_dot(
                                kind,
                                row,
                                &a[..n],
                                &mut g[..n],
                                super::super::rust_simd::dispatch(),
                                true,
                            );
                            let ur = &blob[f.up_offset + r * stride..f.up_offset + (r + 1) * stride];
                            super::super::rust_native_general::group_dot(
                                kind,
                                ur,
                                &a[..n],
                                &mut u[..n],
                                super::super::rust_simd::dispatch(),
                                true,
                            );
                        } else {
                            let base = std::ptr::addr_of!((*s).hq).cast::<[u8; 1024]>();
                            let mut a: [&[u8]; 8] = [&[]; 8];
                            for t in 0..n {
                                a[t] = &*base.add(t);
                            }
                            super::super::rust_native_general::group_dot_bytes(
                                kind,
                                row,
                                FF,
                                &a[..n],
                                &mut g[..n],
                                super::super::rust_simd::dispatch(),
                                false,
                            );
                        }
                        debug_assert_eq!(width, if b.mode == 5 { H } else { FF });
                        for t in 0..n {
                            if b.mode == 5 {
                                ff_ptr.add(t * FF + r).write(super::super::rust_simd::silu(g[t], u[t]));
                            } else {
                                j.out[t].add(r).write(g[t]);
                            }
                        }
                    }
                }
                at += r1 - r0;
            }
        }
    }
    pub(super) fn worker(&self, id: usize, core: i32) {
        super::super::rust_platform::pin(core);
        let mut seen = 0;
        self.parked.0.fetch_add(1, Ordering::AcqRel);
        loop {
            let at = Instant::now();
            let mut spins = 0u32;
            while self.epoch.0.load(Ordering::Acquire) == seen {
                if self.stop.0.load(Ordering::Relaxed) {
                    return;
                }
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins & 1023 != 0 || at.elapsed() < self.spin {
                    continue;
                }
                let mut lk = self.sleep_mu.lock().unwrap_or_else(|p| p.into_inner());
                self.state(id, -2);
                self.sleepers.0.fetch_add(1, Ordering::SeqCst);
                while self.epoch.0.load(Ordering::SeqCst) == seen && !self.stop.0.load(Ordering::Relaxed) {
                    lk = self.sleep_cv.wait(lk).unwrap_or_else(|p| p.into_inner());
                }
                self.sleepers.0.fetch_sub(1, Ordering::Relaxed);
                self.state(id, -1);
            }
            if self.stop.0.load(Ordering::Acquire) {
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
