//! NativePool construction and two-phase dispatch: worker planning and spawn, publishing a phase epoch, batch
//! compute with host requantization between gate/up and down, timing/trace readout, and borrowed-matrix prefetch.

use super::{
    Arc, AtomicBool, AtomicU32, AtomicU64, Batch, Condvar, Duration, Error, FF, H, Instant, Job, Line, MAX_JOBS,
    MAX_ROWS, Mutex, NativeFmt, NativePool, Ordering, PhaseTrace, PreparedJob, Result, Shared, TIMING_STAGES,
    UnsafeCell, allocated, tasks_per_thread, thread, trace,
};

impl NativePool {
    /// Validate the worker request and the CPU; returns the worker stack size, the core list and the worker count.
    fn plan(workers: i32) -> Result<(usize, Vec<i32>, usize)> {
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
        Ok((stack, cores, n))
    }
    pub fn new(workers: i32) -> Result<Self> {
        let (stack, cores, n) = Self::plan(workers)?;
        // LELEKA_POOL_TIMING: `1` the host's stage times, `layers` those and the per-thread times of every phase
        let mode = crate::settings::var("LELEKA_POOL_TIMING").unwrap_or_default();
        let shared = Self::new_shared(n, mode == "layers")?;
        let timing = (mode == "1" || mode == "layers").then_some([0.0; TIMING_STAGES]);
        let mut out = Self { shared, workers: Vec::new(), timing, phases: Vec::new() };
        out.workers.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
        for i in 0..n {
            let core = cores.get(i).copied().unwrap_or(-1);
            out.workers.push(Self::spawn_worker(Arc::clone(&out.shared), i, core, stack)?);
        }
        Ok(out)
    }
    fn new_shared(n: usize, traced: bool) -> Result<Arc<Shared>> {
        let spin = crate::settings::var("STRATA_POOL_SPIN_US")
            .map(|s| Duration::from_micros(super::super::rust_simd::atoi(&s).max(0) as u64))
            .unwrap_or(Duration::from_millis(20));
        Ok(Arc::new(Shared {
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
            tr: traced.then(|| trace::TraceState::new(n)),
            batch: UnsafeCell::new(Self::empty_batch()?),
            act: allocated(MAX_JOBS)?,
            nact: allocated(MAX_JOBS)?,
            split: allocated(MAX_JOBS)?,
            tok_act: allocated(1)?,
            tok_nact: allocated(1)?,
            _scratch: allocated(n + 1)?,
            _single_split: allocated(16)?,
        }))
    }
    fn empty_batch() -> Result<Batch> {
        let format = NativeFmt::new(18, 42)?;
        Ok(Batch { jobs: [Job::default(); MAX_JOBS], format, count: 0, mode: 0, rows: 0, tasks: 1 })
    }
    /// Add the time since `t` (when timing is on) to timing stage `stage`.
    pub(super) fn lap_since(&mut self, t: Option<Instant>, stage: usize) {
        if let (Some(t), Some(acc)) = (t, self.timing.as_mut()) {
            acc[stage] += t.elapsed().as_secs_f64() * 1e3;
        }
    }
    fn spawn_worker(shared: Arc<Shared>, i: usize, core: i32, stack: usize) -> Result<thread::JoinHandle<()>> {
        thread::Builder::new()
            .name(format!("strata-expert-{i}"))
            .stack_size(stack)
            .spawn(move || shared.worker(core, i))
            .map_err(|_| Error::Allocation)
    }
    pub fn workers(&self) -> Result<usize> {
        Ok(self.workers.len())
    }
    pub(super) fn phase(&mut self, mode: u32, rows: usize) {
        self.phase_timed(mode, rows, 0)
    }
    /// `at`: first of the five timing stages of this phase (ignored when timing is off). The stage laps are measurement
    /// timers, not decision logic (instant-now exception in architecture.json).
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
        let (e, tasks) = self.publish_phase(mode, rows);
        lap(2);
        self.shared.drain(e, self.shared.n);
        lap(3);
        self.shared.wait_done(tasks);
        if let Some(tr) = &self.shared.tr {
            self.phases.push(tr.snapshot(mode, tasks));
        }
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
    /// Describe the phase in `batch` and publish it (workers parked); returns the epoch and the task count.
    fn publish_phase(&mut self, mode: u32, rows: usize) -> (u32, usize) {
        let tasks = tasks_per_thread() * (self.shared.n + 1);
        // SAFETY: wait_parked() by the caller proves every worker finished its previous drain and holds no claim, so
        // the host is the only accessor of `batch` until the Release store of `head` below publishes it.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = mode;
            b.rows = rows;
            b.tasks = tasks;
        }
        self.shared.done.0.store(0, Ordering::Relaxed);
        if let Some(tr) = &self.shared.tr {
            tr.begin();
        }
        let e = self.shared.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
        self.shared.head.0.store(((e as u64) << 32) | ((tasks as u64) << 16), Ordering::Release);
        self.shared.publish();
        (e, tasks)
    }
    /// The phases dispatched since the last call (`LELEKA_POOL_TIMING=layers`; empty when off).
    pub fn take_trace(&mut self) -> Vec<PhaseTrace> {
        std::mem::take(&mut self.phases)
    }
    /// The summed stage times since the last call (see `TIMING_STAGES`), zeroed; `None` when timing is off.
    pub fn take_timing(&mut self) -> Option<[f64; TIMING_STAGES]> {
        self.timing.as_mut().map(|t| std::mem::replace(t, [0.0; TIMING_STAGES]))
    }
    /// Shape/format agreement of the whole owned batch (checked before any operand is quantized or published).
    fn check_batch(jobs: &[PreparedJob], f: &NativeFmt) -> Result<()> {
        for j in jobs {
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
        Ok(())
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
        Self::check_batch(jobs, &f)?;
        self.shared.wait_parked();
        // SAFETY: all workers parked; jobs remain exclusively borrowed until both
        // phases finish and workers park again. NativePool::Drop joins before owners.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.format = f;
            b.count = jobs.len();
            for (e, j) in jobs.iter_mut().enumerate() {
                self.shared.describe_owned(b, e, j, f);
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
            self.shared.requantize_split(f, count);
        }
        self.lap_since(t, 6);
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
        for m in experts.iter().flat_map(|x| [x.gate, x.up, x.down]) {
            super::super::rust_platform::will_need(m);
        }
        self.shared.wait_parked();
        self.stage_prefetch(f, experts);
        self.phase(7, experts.len() * (2 * FF + H));
        Ok(())
    }
    /// Describe a read-only prefetch phase over the borrowed experts (workers parked).
    fn stage_prefetch(&mut self, f: NativeFmt, experts: &[super::super::BorrowedExpert<'_>]) {
        // SAFETY: all workers parked; the borrowed matrices outlive the caller, which returns only after the
        // phase finished and the workers parked again. The phase only reads them.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.format = f;
            b.count = experts.len();
            for (e, x) in experts.iter().enumerate() {
                b.jobs[e] = Job { gate: x.gate.as_ptr(), up: x.up.as_ptr(), down: x.down.as_ptr(), ..Job::default() };
            }
        }
    }
}
