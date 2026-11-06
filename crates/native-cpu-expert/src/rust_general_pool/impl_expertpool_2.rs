//! Moved out of the parent module by STRA-338: impl ExpertPool (2), impl Drop_for_ExpertPool.

#[allow(unused_imports)]
use super::*;

impl ExpertPool {
    pub(super) fn split_headers(&mut self, jobs: &[Job]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() > 16 || self.shared.n == 1 || super::super::rust_legacy::oracle_q8_zero_enabled() {
            return self.whole(jobs);
        }
        let t = Instant::now();
        self.load(jobs, None)?;
        let parts = (3 * (self.shared.n + usize::from(self.host_works))).div_ceil(jobs.len()).max(1);
        if jobs.len().checked_mul(parts).is_none_or(|v| v > 65535) {
            self.clear();
            return Err(Error::Shape);
        }
        self.phase(1, jobs.len() * parts, jobs.len() * FF, parts); /* SAFETY: phase() returned => done AND parked; jobs.len() <= 16 = single.len(). */
        unsafe {
            for e in 0..jobs.len() {
                let z = &mut *self.shared.single[e].get();
                if let Err(error) = z.a2.quantize(&z.ff) {
                    self.clear();
                    return Err(error);
                }
            }
        }
        self.phase(2, jobs.len() * parts, jobs.len() * H, parts);
        self.clear();
        self.phase[1] += t.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
    pub fn run_split_multi(&mut self, jobs: &mut [PlanarJobMulti<'_>]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut all = Vec::new();
        all.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
        for j in jobs {
            if j.blob.len() != super::super::rust_legacy::BLOB
                || j.activation.is_empty()
                || j.activation.len() > 8
                || j.activation.len() != j.output.len()
                || j.output.iter().any(|o| o.len() != H)
                || j.activation.iter().any(|a| a.0.nchunks != 80)
                || !super::super::rust_legacy::legacy_supported()
            {
                return Err(Error::Shape);
            }
            let mut h = Job { blob: j.blob.as_ptr(), len: j.blob.len(), nt: j.activation.len(), ..Job::default() };
            for t in 0..h.nt {
                h.a[t] = j.activation[t];
                h.out[t] = j.output[t].as_mut_ptr();
            }
            all.push(h);
        }
        if all.len() > 96 || super::super::rust_legacy::oracle_q8_zero_enabled() {
            let mut singles = Vec::new();
            singles.try_reserve_exact(all.len().checked_mul(8).ok_or(Error::Shape)?).map_err(|_| Error::Allocation)?;
            for j in all {
                for t in 0..j.nt {
                    let mut h = j;
                    h.nt = 1;
                    h.a[0] = j.a[t];
                    h.out[0] = j.out[t];
                    singles.push(h);
                }
            }
            for c in singles.chunks(16) {
                self.split_headers(c)?;
            }
            return Ok(());
        }
        self.multi(&all, None)
    }
    pub fn run_split_multi_native(&mut self, f: &NativeFormat, jobs: &mut [NativeJobMulti<'_>]) -> Result<()> {
        f.validate()?;
        if f.n_embd != H || f.n_ff != FF {
            return Err(Error::Shape);
        }
        let mut all = Vec::new();
        all.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
        for j in jobs {
            let n = j.output.len();
            if j.blob.len() != f.bytes || n == 0 || n > 8 || j.output.iter().any(|v| v.len() != H) {
                return Err(Error::Shape);
            }
            let q2 = f.gu.original_id() == 42;
            if (q2 && j.planar.len() != n) || (!q2 && j.activation.len() != n) {
                return Err(Error::Shape);
            }
            let mut h = Job { blob: j.blob.as_ptr(), len: j.blob.len(), nt: n, ..Job::default() };
            for t in 0..n {
                if q2 {
                    if j.planar[t].0.nchunks != 80 {
                        return Err(Error::Shape);
                    }
                    h.a[t] = j.planar[t];
                } else {
                    j.activation[t].check(f.gu, H)?;
                    h.na[t] = j.activation[t];
                }
                h.out[t] = j.output[t].as_mut_ptr();
            }
            all.push(h);
        }
        let elapsed = Instant::now();
        let before = self.phase[1];
        for c in all.chunks(96) {
            self.multi(c, Some(f.clone()))?;
        }
        self.phase[1] = before + elapsed.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
    pub(super) fn multi(&mut self, jobs: &[Job], fmt: Option<NativeFormat>) -> Result<()> {
        let outer = Instant::now();
        let n = jobs.len();
        if n == 0 {
            return Ok(());
        }
        self.load(jobs, fmt.clone())?;
        let t0 = if fmt.is_some() { Instant::now() } else { outer };
        let tasks = 3 * (self.shared.n + usize::from(self.host_works));
        self.phase(if fmt.is_some() { 5 } else { 3 }, tasks, n * FF, 1);
        let t1 = Instant::now(); /* SAFETY: phase() returned => done AND parked; n <= 96 = split.len(); nt <= 8 (validated by the run_split_multi* callers). */
        unsafe {
            for e in 0..n {
                let s = &mut *self.shared.split[e].get();
                for t in 0..jobs[e].nt {
                    if let Some(f) = &fmt {
                        if f.down.original_id() == 42 {
                            let a = &mut s.a2[t].0;
                            if super::super::rust_simd::dispatch().avx512 {
                                super::super::rust_quant::q8_one_avx512(&s.ff[t], a);
                            } else {
                                super::super::rust_quant::q8_one_avx2(&s.ff[t], a);
                            }
                        } else {
                            super::super::rust_ggml::quantize_raw(f.down, &s.ff[t], &mut s.hq[t]);
                        }
                    } else {
                        if let Err(error) = s.a2[t].quantize(&s.ff[t]) {
                            self.clear();
                            return Err(error);
                        }
                    }
                }
            }
        }
        let t2 = Instant::now();
        self.phase(if fmt.is_some() { 6 } else { 4 }, tasks, n * H, 1);
        let t3 = Instant::now();
        self.ms_multi_gu += (t1 - t0).as_secs_f64() * 1000.0;
        self.ms_multi_q += (t2 - t1).as_secs_f64() * 1000.0;
        self.ms_multi_down += (t3 - t2).as_secs_f64() * 1000.0;
        let next_bytes = self
            .multi_bytes
            .checked_add((n as u64) * (fmt.as_ref().map_or(super::super::rust_legacy::BLOB, |f| f.bytes) as u64));
        self.clear();
        self.multi_bytes = next_bytes.ok_or(Error::Shape)?;
        self.phase[1] += (t3 - t0).as_secs_f64() * 1000.0;
        Ok(())
    }
}
impl Drop for ExpertPool {
    fn drop(&mut self) {
        self.shared.stop.0.store(true, Ordering::Release);
        self.shared.publish();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
