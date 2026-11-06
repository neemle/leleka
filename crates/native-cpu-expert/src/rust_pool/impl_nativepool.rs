//! Moved out of the parent module by STRA-338: impl NativePool.

#[allow(unused_imports)]
use super::*;

impl NativePool {
    pub fn new(workers: i32) -> Result<Self> {
        if !(0..=15).contains(&workers) {
            return Err(Error::Shape);
        }
        let stack = super::super::rust_platform::stack_size()?;
        if !super::super::rust_simd::avx2_ok()
            || super::super::rust_simd::avx512_ok() && !super::super::rust_simd::dq_ok()
        {
            return Err(Error::Unsupported);
        }
        let cores = super::super::rust_platform::cores(true);
        if workers == 0 && cores.len() > 15 {
            return Err(Error::Unsupported);
        }
        let n = if workers > 0 { workers as usize } else { cores.len().max(1) };
        let spin = std::env::var("STRATA_POOL_SPIN_US")
            .map(|s| Duration::from_micros(super::super::rust_simd::atoi(&s).max(0) as u64))
            .unwrap_or(Duration::from_millis(20));
        let shared = Arc::new(Shared {
            head: Line(AtomicU64::new(0)),
            done: Line(AtomicU32::new(0)),
            parked: Line(AtomicU32::new(0)),
            epoch: Line(AtomicU32::new(0)),
            stop: Line(AtomicBool::new(false)),
            sleepers: Line(AtomicU32::new(0)),
            sleep_mu: Mutex::new(()),
            sleep_cv: Condvar::new(),
            spin,
            n,
            batch: UnsafeCell::new(Batch {
                jobs: [Job::default(); MAX_JOBS],
                format: NativeFmt::new(18, 42)?,
                count: 0,
                mode: 0,
                rows: 0,
                tasks: 1,
            }),
            act: allocated(MAX_JOBS)?,
            nact: allocated(MAX_JOBS)?,
            split: allocated(MAX_JOBS)?,
            tok_act: allocated(1)?,
            tok_nact: allocated(1)?,
            _scratch: allocated(n + 1)?,
            _single_split: allocated(16)?,
        });
        let timing = std::env::var("LELEKA_POOL_TIMING").is_ok_and(|v| v == "1").then_some([0.0; TIMING_STAGES]);
        let mut out = Self { shared, workers: Vec::new(), timing };
        out.workers.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
        for i in 0..n {
            let shared = Arc::clone(&out.shared);
            let core = cores.get(i).copied().unwrap_or(-1);
            out.workers.push(
                thread::Builder::new()
                    .name(format!("strata-expert-{i}"))
                    .stack_size(stack)
                    .spawn(move || shared.worker(core))
                    .map_err(|_| Error::Allocation)?,
            );
        }
        Ok(out)
    }
    pub fn workers(&self) -> Result<usize> {
        Ok(self.workers.len())
    }
    pub(super) fn phase(&mut self, mode: u32, rows: usize) {
        self.phase_timed(mode, rows, 0)
    }
    /// `at`: first of the five timing stages of this phase (ignored when timing is off).
    pub(super) fn phase_timed(&mut self, mode: u32, rows: usize, at: usize) {
        let on = self.timing.is_some();
        let mut t = [None; 6];
        let mut lap = |i: usize| {
            if on {
                t[i] = Some(Instant::now());
            }
        };
        lap(0);
        self.shared.wait_parked();
        lap(1);
        let tasks = tasks_per_thread() * (self.shared.n + 1); /* SAFETY: wait_parked() above proves every worker finished its previous drain and holds no claim, so the host is the only accessor of `batch` until the Release store of `head` below publishes it. */
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = mode;
            b.rows = rows;
            b.tasks = tasks;
        }
        self.shared.done.0.store(0, Ordering::Relaxed);
        let e = self.shared.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
        self.shared.head.0.store(((e as u64) << 32) | ((tasks as u64) << 16), Ordering::Release);
        self.shared.publish();
        lap(2);
        self.shared.drain(e);
        lap(3);
        self.shared.wait_done(tasks);
        lap(4);
        self.shared.wait_parked();
        lap(5);
        if let Some(acc) = self.timing.as_mut() {
            for i in 0..5 {
                if let (Some(a), Some(b)) = (t[i], t[i + 1]) {
                    acc[at + i] += b.duration_since(a).as_secs_f64() * 1e3;
                }
            }
        }
    }
    /// The summed stage times since the last call (see `TIMING_STAGES`), zeroed; `None` when timing is off.
    pub fn take_timing(&mut self) -> Option<[f64; TIMING_STAGES]> {
        self.timing.as_mut().map(|t| std::mem::replace(t, [0.0; TIMING_STAGES]))
    }
    pub fn compute_batch(&mut self, jobs: &mut [PreparedJob]) -> Result<()> {
        if !(1..=MAX_JOBS).contains(&jobs.len()) {
            return Err(Error::Shape);
        }
        let gu = jobs[0].gu;
        let down = jobs[0].down;
        if jobs.iter().any(|j| j.gu != gu || j.down != down) {
            return Err(Error::Shape);
        }
        let f = NativeFmt::new(gu.kind(), down.kind())?;
        // Validate the ENTIRE batch before touching quantized operands or publication.
        for j in jobs.iter() {
            if !(1..=MAX_ROWS).contains(&j.rows)
                || j.input.len() != j.rows * H
                || j.output.len() != j.rows * H
                || j.gate_bytes != f.up_off
                || j.up_bytes != f.up_off
                || j.down_bytes != f.bytes - f.down_off
            {
                return Err(Error::Shape);
            }
            if j.input.iter().any(|x| !x.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        self.shared.wait_parked();
        // SAFETY: all workers parked; jobs remain exclusively borrowed until both
        // phases finish and workers park again. NativePool::Drop joins before owners.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.format = f;
            b.count = jobs.len();
            for (e, j) in jobs.iter_mut().enumerate() {
                let p = j.blob.as_ptr();
                b.jobs[e] = Job {
                    gate: p,
                    up: p.add(f.up_off),
                    down: p.add(f.down_off),
                    rows: j.rows as i32,
                    ..Job::default()
                };
                for t in 0..j.rows {
                    let x = &j.input[t * H..(t + 1) * H];
                    b.jobs[e].output[t] = j.output.as_mut_ptr().add(t * H);
                    b.jobs[e].act[t] = (*self.shared.act[e].get()).as_ptr().add(t);
                    b.jobs[e].nact[t] = (*self.shared.nact[e].get()).as_ptr().add(t).cast();
                    let ptr = (*self.shared.act[e].get()).as_mut_ptr().add(t);
                    if f.gu == 42 {
                        if dispatch().avx512 {
                            super::super::rust_quant::q8_one_avx512(x, &mut *ptr);
                        } else {
                            super::super::rust_quant::q8_one_avx2(x, &mut *ptr);
                        }
                    } else {
                        let ptr = (*self.shared.nact[e].get()).as_mut_ptr().add(t);
                        super::super::rust_quant::q8_k(x, &mut (*ptr).q);
                    }
                }
            }
        }
        self.run_published(f, jobs.len());
        if jobs.iter().any(|j| j.output.iter().any(|v| !v.is_finite())) { Err(Error::NonFinite) } else { Ok(()) }
    }
    /// Gate/up phase, the host requantization of every job's hidden rows, then the down phase, over the
    /// `count` jobs already described in the batch (workers parked).
    pub(super) fn run_published(&mut self, f: NativeFmt, count: usize) {
        self.phase_timed(5, count * FF, 1);
        let t = self.timing.is_some().then(Instant::now);
        // SAFETY: all workers parked after phase 5; job rows were admitted before publication.
        unsafe {
            let b = &*self.shared.batch.get();
            for e in 0..count {
                let rows = b.jobs[e].rows as usize;
                let s = &mut *self.shared.split[e].get();
                for t in 0..rows {
                    if f.down == 42 {
                        if dispatch().avx512 {
                            super::super::rust_quant::q8_one_avx512(&s.ff[t], &mut s.a2[t]);
                        } else {
                            super::super::rust_quant::q8_one_avx2(&s.ff[t], &mut s.a2[t]);
                        }
                    } else {
                        super::super::rust_quant::q8_zero(&s.ff[t], &mut s.hq[t].q);
                    }
                }
            }
        }
        if let (Some(t), Some(acc)) = (t, self.timing.as_mut()) {
            acc[6] += t.elapsed().as_secs_f64() * 1e3;
        }
        self.phase_timed(6, count * H, 7);
    }
    /// Fault the borrowed matrices in on every worker (and the caller) after `MADV_WILLNEED` on all of
    /// them: a file-mapped source's misses become many outstanding reads instead of one serial stream
    /// (expert_source.cpp `prefetch` on its fetch threads). Reads only; nothing is computed or written.
    pub fn prefetch_borrowed(
        &mut self,
        gu: i32,
        down: i32,
        experts: &[super::super::BorrowedExpert<'_>],
    ) -> Result<()> {
        let f = NativeFmt::new(gu, down)?;
        if !(1..=MAX_JOBS).contains(&experts.len()) {
            return Err(Error::Shape);
        }
        for x in experts {
            if x.gate.len() != f.up_off || x.up.len() != f.up_off || x.down.len() != f.bytes - f.down_off {
                return Err(Error::Shape);
            }
        }
        for x in experts {
            for m in [x.gate, x.up, x.down] {
                super::super::rust_platform::will_need(m);
            }
        }
        self.shared.wait_parked();
        // SAFETY: all workers parked; the borrowed matrices outlive this call, which returns only after the
        // phase finished and the workers parked again. The phase only reads them.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.format = f;
            b.count = experts.len();
            for (e, x) in experts.iter().enumerate() {
                b.jobs[e] = Job { gate: x.gate.as_ptr(), up: x.up.as_ptr(), down: x.down.as_ptr(), ..Job::default() };
            }
        }
        self.phase(7, experts.len() * (2 * FF + H));
        Ok(())
    }
}
