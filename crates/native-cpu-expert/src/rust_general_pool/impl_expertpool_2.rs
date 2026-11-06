//! Moved out of the parent module by STRA-338: impl ExpertPool (2), impl Drop_for_ExpertPool.

#[allow(unused_imports)]
use super::*;

/// True when a multi-token planar job has the shape and the CPU support of the legacy planar Q2 path.
fn check_planar_multi(j: &PlanarJobMulti<'_>) -> bool {
    j.blob.len() == super::super::rust_legacy::BLOB
        && !j.activation.is_empty()
        && j.activation.len() <= 8
        && j.activation.len() == j.output.len()
        && j.output.iter().all(|o| o.len() == H)
        && j.activation.iter().all(|a| a.0.nchunks == 80)
        && super::super::rust_legacy::legacy_supported()
}

/// The job header of one multi-token planar job, or `Shape` when it is not admitted by the legacy Q2 path.
fn planar_multi_header(j: &mut PlanarJobMulti<'_>) -> Result<Job> {
    if !check_planar_multi(j) {
        return Err(Error::Shape);
    }
    let mut h = Job { blob: j.blob.as_ptr(), len: j.blob.len(), nt: j.activation.len(), ..Job::default() };
    for t in 0..h.nt {
        h.a[t] = j.activation[t];
        h.out[t] = j.output[t].as_mut_ptr();
    }
    Ok(h)
}

/// One single-token job per token of every job, in job order (the fallback for more than 96 jobs or the oracle).
fn single_token_headers(all: Vec<Job>) -> Result<Vec<Job>> {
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
    Ok(singles)
}

/// True when the output and activations of a native job fit the format (`n` tokens of `H` floats, `n` in 1..=8).
fn check_native_shape(f: &NativeFormat, j: &NativeJobMulti<'_>) -> bool {
    let n = j.output.len();
    j.blob.len() == f.bytes && n != 0 && n <= 8 && j.output.iter().all(|v| v.len() == H)
}

/// The job header of one native job: the planar activations of a Q2_0 gate/up format, the native ones otherwise.
fn native_multi_header(f: &NativeFormat, j: &mut NativeJobMulti<'_>) -> Result<Job> {
    if !check_native_shape(f, j) {
        return Err(Error::Shape);
    }
    let n = j.output.len();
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
    Ok(h)
}

/// Requantizes the gate/up result `ff[t]` of token `t` into the input of the down matrix.
///
/// # Safety
/// AVX2 (and AVX-512 when `dispatch().avx512`) admitted by `ExpertPool::new`; `hq[t]` is a 1024-byte row.
unsafe fn quantize_down_input(f: &NativeFormat, s: &mut Split, t: usize) {
    unsafe {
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
    }
}

/// Token `t` of a split cell: the native requantization for a given format, the planar one otherwise (the only
/// fallible one).
///
/// # Safety
/// As `quantize_down_input`.
unsafe fn quantize_hidden_row(s: &mut Split, t: usize, fmt: Option<&NativeFormat>) -> Result<()> {
    unsafe {
        match fmt {
            Some(f) => {
                quantize_down_input(f, s, t);
                Ok(())
            }
            None => s.a2[t].quantize(&s.ff[t]),
        }
    }
}

impl ExpertPool {
    pub(super) fn split_headers(&mut self, jobs: &[Job]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() > 16 || self.shared.n == 1 || super::super::rust_legacy::oracle_q8_zero_enabled() {
            return self.whole(jobs);
        }
        let t = Instant::now();
        self.split_loaded(jobs, t)
    }
    pub fn run_split_multi(&mut self, jobs: &mut [PlanarJobMulti<'_>]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut all = Vec::new();
        all.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
        for j in jobs {
            all.push(planar_multi_header(j)?);
        }
        if all.len() > 96 || super::super::rust_legacy::oracle_q8_zero_enabled() {
            let singles = single_token_headers(all)?;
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
            all.push(native_multi_header(f, j)?);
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
        let t1 = Instant::now();
        if let Err(error) = self.requantize_hidden(jobs, fmt.as_ref()) {
            self.clear();
            return Err(error);
        }
        let t2 = Instant::now();
        self.phase(if fmt.is_some() { 6 } else { 4 }, tasks, n * H, 1);
        let t3 = Instant::now();
        self.finish_multi(n, fmt.as_ref(), [t0, t1, t2, t3])
    }
    /// Quantizes the gate/up results of every token of every job into the input of the down phase; the first failure
    /// is returned (the caller clears the batch).
    fn requantize_hidden(&mut self, jobs: &[Job], fmt: Option<&NativeFormat>) -> Result<()> {
        // SAFETY: phase() returned => done AND parked; n <= 96 = split.len(); nt <= 8 (validated by the
        // run_split_multi* callers).
        unsafe {
            for (e, job) in jobs.iter().enumerate() {
                let s = &mut *self.shared.split[e].get();
                for t in 0..job.nt {
                    quantize_hidden_row(s, t, fmt)?;
                }
            }
        }
        Ok(())
    }
    /// Adds the stage times of one `multi` call (`t` are the four stage instants) and its bytes, then clears the batch.
    fn finish_multi(&mut self, n: usize, fmt: Option<&NativeFormat>, t: [Instant; 4]) -> Result<()> {
        let [t0, t1, t2, t3] = t;
        self.ms_multi_gu += (t1 - t0).as_secs_f64() * 1000.0;
        self.ms_multi_q += (t2 - t1).as_secs_f64() * 1000.0;
        self.ms_multi_down += (t3 - t2).as_secs_f64() * 1000.0;
        let next_bytes = self
            .multi_bytes
            .checked_add((n as u64) * (fmt.map_or(super::super::rust_legacy::BLOB, |f| f.bytes) as u64));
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
