//! Moved out of the parent module by STRA-338: impl NativePool.

#[allow(unused_imports)]
use super::*;

/// The CPU capability the pool needs: AVX2, and the AVX-512 DQ extension when AVX-512 is on.
fn require_cpu_features() -> Result<()> {
    if !super::super::rust_simd::avx2_ok() || super::super::rust_simd::avx512_ok() && !super::super::rust_simd::dq_ok()
    {
        return Err(Error::Unsupported);
    }
    Ok(())
}

/// The worker count: `workers` when positive, else one per physical core (at most 15).
fn pool_size(workers: i32, cores: &[i32]) -> Result<usize> {
    if workers == 0 && cores.len() > 15 {
        return Err(Error::Unsupported);
    }
    Ok(if workers > 0 { workers as usize } else { cores.len().max(1) })
}

/// How long an idle worker spins before it sleeps: `STRATA_POOL_SPIN_US` microseconds, else 20 ms.
fn spin_from_env() -> Duration {
    std::env::var("STRATA_POOL_SPIN_US")
        .map(|s| Duration::from_micros(super::super::rust_simd::atoi(&s).max(0) as u64))
        .unwrap_or(Duration::from_millis(20))
}

/// `LELEKA_POOL_TIMING=1`: the stage accumulators of the host, zeroed.
fn timing_from_env() -> Option<[f64; TIMING_STAGES]> {
    std::env::var("LELEKA_POOL_TIMING").is_ok_and(|v| v == "1").then_some([0.0; TIMING_STAGES])
}

/// The shared state of a pool of `n` workers: the claim/park words and all scratch cells, allocated fallibly.
fn new_shared(n: usize, spin: Duration) -> Result<Arc<Shared>> {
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
    }))
}

/// The instants at the six stage boundaries of one phase (`None` when timing is off: no clock is read).
struct Laps {
    on: bool,
    t: [Option<Instant>; 6],
}
impl Laps {
    fn new(on: bool) -> Self {
        Self { on, t: [None; 6] }
    }
    fn lap(&mut self, i: usize) {
        if self.on {
            self.t[i] = Some(Instant::now());
        }
    }
    /// Adds the five stage durations to `acc[at..at + 5]` (ms).
    fn add_to(&self, acc: &mut [f64; TIMING_STAGES], at: usize) {
        for i in 0..5 {
            if let (Some(a), Some(b)) = (self.t[i], self.t[i + 1]) {
                acc[at + i] += b.duration_since(a).as_secs_f64() * 1e3;
            }
        }
    }
}

/// True when the shapes of one owned job fit the format `f`.
fn check_job_shape(j: &PreparedJob, f: &NativeFmt) -> bool {
    (1..=MAX_ROWS).contains(&j.rows)
        && j.input.len() == j.rows * H
        && j.output.len() == j.rows * H
        && j.gate_bytes == f.up_off
        && j.up_bytes == f.up_off
        && j.down_bytes == f.bytes - f.down_off
}

/// The format shared by every job of a batch, or `Shape` when the batch is empty, too long or mixed.
fn batch_format(jobs: &[PreparedJob]) -> Result<NativeFmt> {
    if !(1..=MAX_JOBS).contains(&jobs.len()) {
        return Err(Error::Shape);
    }
    let gu = jobs[0].gu;
    let down = jobs[0].down;
    if jobs.iter().any(|j| j.gu != gu || j.down != down) {
        return Err(Error::Shape);
    }
    NativeFmt::new(gu.kind(), down.kind())
}

/// The shape and the finite input of one owned job.
fn validate_batch_job(j: &PreparedJob, f: &NativeFmt) -> Result<()> {
    if !check_job_shape(j, f) {
        return Err(Error::Shape);
    }
    if j.input.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

/// True when the three matrices of a borrowed expert have the extents of the format `f`.
pub(super) fn check_extents(x: &super::super::BorrowedExpert<'_>, f: &NativeFmt) -> bool {
    x.gate.len() == f.up_off && x.up.len() == f.up_off && x.down.len() == f.bytes - f.down_off
}

/// Q8 quantization of one token for a Q2_0 matrix, by the process kernel family.
///
/// # Safety
/// AVX2 (and AVX-512 when `dispatch().avx512`) admitted by `NativePool::new`.
pub(super) unsafe fn quantize_q2_act(x: &[f32], a: &mut ActQ) {
    unsafe {
        if dispatch().avx512 {
            super::super::rust_quant::q8_one_avx512(x, a);
        } else {
            super::super::rust_quant::q8_one_avx2(x, a);
        }
    }
}

/// Row `t` of a split cell: the hidden row requantized as the input of the down matrix.
///
/// # Safety
/// As `quantize_q2_act`.
unsafe fn requantize_hidden_row(f: NativeFmt, s: &mut SplitBuf, t: usize) {
    unsafe {
        if f.down == 42 {
            quantize_q2_act(&s.ff[t], &mut s.a2[t]);
        } else {
            super::super::rust_quant::q8_zero(&s.ff[t], &mut s.hq[t].q);
        }
    }
}

impl NativePool {
    pub fn new(workers: i32) -> Result<Self> {
        if !(0..=15).contains(&workers) {
            return Err(Error::Shape);
        }
        let stack = super::super::rust_platform::stack_size()?;
        require_cpu_features()?;
        let cores = super::super::rust_platform::cores(true);
        let n = pool_size(workers, &cores)?;
        let shared = new_shared(n, spin_from_env())?;
        let mut out = Self { shared, workers: Vec::new(), timing: timing_from_env() };
        out.spawn_workers(n, &cores, stack)?;
        Ok(out)
    }
    /// Starts the `n` worker threads, worker `i` pinned to `cores[i]` when there is one; a failure returns with the
    /// pool dropped by the caller (stop + join).
    fn spawn_workers(&mut self, n: usize, cores: &[i32], stack: usize) -> Result<()> {
        self.workers.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
        for i in 0..n {
            let shared = Arc::clone(&self.shared);
            let core = cores.get(i).copied().unwrap_or(-1);
            let handle = thread::Builder::new()
                .name(format!("strata-expert-{i}"))
                .stack_size(stack)
                .spawn(move || shared.worker(core))
                .map_err(|_| Error::Allocation)?;
            self.workers.push(handle);
        }
        Ok(())
    }
    pub fn workers(&self) -> Result<usize> {
        Ok(self.workers.len())
    }
    pub(super) fn phase(&mut self, mode: u32, rows: usize) {
        self.phase_timed(mode, rows, 0)
    }
    /// `at`: first of the five timing stages of this phase (ignored when timing is off).
    pub(super) fn phase_timed(&mut self, mode: u32, rows: usize, at: usize) {
        let mut laps = Laps::new(self.timing.is_some());
        laps.lap(0);
        self.shared.wait_parked();
        laps.lap(1);
        let (e, tasks) = self.open_phase(mode, rows);
        laps.lap(2);
        self.shared.drain(e);
        laps.lap(3);
        self.shared.wait_done(tasks);
        laps.lap(4);
        self.shared.wait_parked();
        laps.lap(5);
        if let Some(acc) = self.timing.as_mut() {
            laps.add_to(acc, at);
        }
    }
    /// Publishes the phase `mode` over `rows` rows of the loaded batch (workers parked); returns its epoch and tasks.
    fn open_phase(&mut self, mode: u32, rows: usize) -> (u32, usize) {
        let tasks = tasks_per_thread() * (self.shared.n + 1);
        // SAFETY: wait_parked() by the caller proves every worker finished its previous drain and holds no claim, so
        // the host is the only accessor of `batch` until the Release store of `head` publishes it.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = mode;
            b.rows = rows;
            b.tasks = tasks;
        }
        (self.shared.open_epoch(tasks), tasks)
    }
    /// The summed stage times since the last call (see `TIMING_STAGES`), zeroed; `None` when timing is off.
    pub fn take_timing(&mut self) -> Option<[f64; TIMING_STAGES]> {
        self.timing.as_mut().map(|t| std::mem::replace(t, [0.0; TIMING_STAGES]))
    }
    pub fn compute_batch(&mut self, jobs: &mut [PreparedJob]) -> Result<()> {
        let f = batch_format(jobs)?;
        // Validate the ENTIRE batch before touching quantized operands or publication.
        for j in jobs.iter() {
            validate_batch_job(j, &f)?;
        }
        self.shared.wait_parked();
        // SAFETY: all workers parked; jobs remain exclusively borrowed until both
        // phases finish and workers park again. NativePool::Drop joins before owners.
        unsafe {
            self.load_batch(jobs, f);
        }
        self.run_published(f, jobs.len());
        if jobs.iter().any(|j| j.output.iter().any(|v| !v.is_finite())) { Err(Error::NonFinite) } else { Ok(()) }
    }
    /// Describes every owned job in the batch and quantizes its input rows.
    ///
    /// # Safety
    /// All workers parked; `jobs` stay borrowed until both phases finished and the workers parked again.
    unsafe fn load_batch(&mut self, jobs: &mut [PreparedJob], f: NativeFmt) {
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.format = f;
            b.count = jobs.len();
            for (e, j) in jobs.iter_mut().enumerate() {
                self.describe_job(b, e, j, f);
            }
        }
    }
    /// Job `e` of the batch: the three matrices of the blob, the output rows and the quantized input rows.
    ///
    /// # Safety
    /// As `load_batch`.
    unsafe fn describe_job(&self, b: &mut Batch, e: usize, j: &mut PreparedJob, f: NativeFmt) {
        unsafe {
            let p = j.blob.as_ptr();
            b.jobs[e] =
                Job { gate: p, up: p.add(f.up_off), down: p.add(f.down_off), rows: j.rows as i32, ..Job::default() };
            for t in 0..j.rows {
                let x = &j.input[t * H..(t + 1) * H];
                b.jobs[e].output[t] = j.output.as_mut_ptr().add(t * H);
                b.jobs[e].act[t] = (*self.shared.act[e].get()).as_ptr().add(t);
                b.jobs[e].nact[t] = (*self.shared.nact[e].get()).as_ptr().add(t).cast();
                self.quantize_input(e, t, x, f);
            }
        }
    }
    /// Quantizes input row `t` of job `e` into its activation cell: Q8 (one) for Q2_0, Q8_K otherwise.
    ///
    /// # Safety
    /// As `load_batch`.
    unsafe fn quantize_input(&self, e: usize, t: usize, x: &[f32], f: NativeFmt) {
        unsafe {
            if f.gu == 42 {
                let ptr = (*self.shared.act[e].get()).as_mut_ptr().add(t);
                quantize_q2_act(x, &mut *ptr);
            } else {
                let ptr = (*self.shared.nact[e].get()).as_mut_ptr().add(t);
                super::super::rust_quant::q8_k(x, &mut (*ptr).q);
            }
        }
    }
    /// Gate/up phase, the host requantization of the hidden rows of every job, then the down phase, over the
    /// `count` jobs already described in the batch (workers parked).
    pub(super) fn run_published(&mut self, f: NativeFmt, count: usize) {
        self.phase_timed(5, count * FF, 1);
        let t = self.timing.is_some().then(Instant::now);
        self.requantize_hidden(f, count);
        if let (Some(t), Some(acc)) = (t, self.timing.as_mut()) {
            acc[6] += t.elapsed().as_secs_f64() * 1e3;
        }
        self.phase_timed(6, count * H, 7);
    }
    /// The host requantization of the hidden rows of the first `count` jobs, between the gate/up and the down phase.
    fn requantize_hidden(&self, f: NativeFmt, count: usize) {
        // SAFETY: all workers parked after phase 5; job rows were admitted before publication.
        unsafe {
            let b = &*self.shared.batch.get();
            for (e, job) in b.jobs[..count].iter().enumerate() {
                let s = &mut *self.shared.split[e].get();
                for t in 0..job.rows as usize {
                    requantize_hidden_row(f, s, t);
                }
            }
        }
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
            if !check_extents(x, &f) {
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
            self.load_prefetch(experts, f);
        }
        self.phase(7, experts.len() * (2 * FF + H));
        Ok(())
    }
    /// Describes the borrowed matrices of every expert in the batch (no pairs, no activations).
    ///
    /// # Safety
    /// As the `unsafe` block of `prefetch_borrowed`.
    unsafe fn load_prefetch(&mut self, experts: &[super::super::BorrowedExpert<'_>], f: NativeFmt) {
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
