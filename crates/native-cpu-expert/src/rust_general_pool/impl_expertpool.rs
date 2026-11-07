//! Moved out of the parent module by STRA-338: impl ExpertPool.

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

/// The worker count: `workers` when positive, else the cores the topology leaves for workers.
fn worker_count(workers: i32, topology: &CpuTopology, affinity: PoolAffinity) -> usize {
    if workers > 0 {
        workers as usize
    } else if topology.is_hybrid && affinity != PoolAffinity::All {
        topology.p_cores.saturating_sub(1).max(1)
    } else {
        topology.worker_cores.len().max(1)
    }
}

/// How long an idle worker spins before it sleeps: `STRATA_POOL_SPIN_US` microseconds, else 20 ms.
fn spin_from_env() -> Duration {
    std::env::var("STRATA_POOL_SPIN_US")
        .map(|s| Duration::from_micros(super::super::rust_simd::atoi(&s).max(0) as u64))
        .unwrap_or(Duration::from_millis(20))
}

/// The shared state of a pool of `n` workers: the claim/park words and all scratch cells, allocated fallibly.
fn new_shared(n: usize, spin: Duration) -> Result<Arc<Shared>> {
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(96).map_err(|_| Error::Allocation)?;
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
        batch: UnsafeCell::new(Batch { jobs, format: None, mode: 0, rows: 0, tasks: 1, parts: 1 }),
        split: cells::<Split>(96)?,
        scratch: cells::<SingleScratch>(n + 1)?,
        single: cells::<SingleSplit>(16)?,
        states: alloc_with(n, || AtomicI32::new(-1))?,
        host: AtomicI32::new(-10),
        host_ms: AtomicI64::new(now_ms()),
    }))
}

impl ExpertPool {
    pub fn new(workers: i32, pin: bool, host_works: bool, affinity: PoolAffinity) -> Result<Self> {
        require_cpu_features()?;
        let topology = super::super::rust_topology::detect_cpu_topology(true, affinity);
        let n = worker_count(workers, &topology, affinity);
        if n.checked_add(1).and_then(|v| v.checked_mul(3)).is_none_or(|v| v > 65535) {
            return Err(Error::Shape);
        }
        let shared = new_shared(n, spin_from_env())?;
        let mut pool = Self {
            shared,
            threads: Vec::new(),
            topology,
            affinity,
            host_works,
            ms_multi_gu: 0.0,
            ms_multi_q: 0.0,
            ms_multi_down: 0.0,
            multi_bytes: 0,
            phase: [0.0; 3],
        };
        pool.spawn_workers(n, pin)?;
        Ok(pool)
    }
    /// Starts the `n` worker threads; a failure returns with the pool dropped by the caller (stop + join).
    fn spawn_workers(&mut self, n: usize, pin: bool) -> Result<()> {
        self.threads.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
        for i in 0..n {
            let core = if pin { self.topology.worker_cores.get(i).copied().unwrap_or(-1) } else { -1 };
            let handle = self.spawn_worker(i, core)?;
            self.threads.push(handle);
        }
        Ok(())
    }
    fn spawn_worker(&self, i: usize, core: i32) -> Result<thread::JoinHandle<()>> {
        let s = Arc::clone(&self.shared);
        thread::Builder::new()
            .name(format!("strata-general-expert-{i}"))
            .spawn(move || {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.worker(i, core))).is_err() {
                    std::process::abort();
                }
            })
            .map_err(|_| Error::Allocation)
    }
    pub fn workers(&self) -> usize {
        self.shared.n
    }
    pub fn owned_bytes(&self) -> Result<usize> {
        let s = &self.shared;
        // SAFETY: &self excludes the &mut self phase methods, so the host is not writing `batch`; workers only read it.
        let b = unsafe { &*s.batch.get() };
        let terms = [
            (s.split.capacity(), std::mem::size_of::<UnsafeCell<Split>>()),
            (s.scratch.capacity(), std::mem::size_of::<UnsafeCell<SingleScratch>>()),
            (s.single.capacity(), std::mem::size_of::<UnsafeCell<SingleSplit>>()),
            (s.states.capacity(), std::mem::size_of::<AtomicI32>()),
            (b.jobs.capacity(), std::mem::size_of::<Job>()),
            (self.threads.capacity(), std::mem::size_of::<thread::JoinHandle<()>>()),
            (self.topology.worker_cores.capacity(), std::mem::size_of::<i32>()),
        ];
        let mut bytes = std::mem::size_of::<Self>().checked_add(std::mem::size_of::<Shared>()).ok_or(Error::Shape)?;
        for (n, size) in terms {
            bytes = bytes.checked_add(n.checked_mul(size).ok_or(Error::Shape)?).ok_or(Error::Shape)?;
        }
        Ok(bytes)
    }
    pub fn pauses(&self) -> i64 {
        0
    }
    pub fn phase_ms(&self) -> [f64; 3] {
        self.phase
    }
    pub fn diagnostic(&self) -> Diagnostic {
        let s = &self.shared;
        let h = s.head.0.load(Ordering::SeqCst);
        Diagnostic {
            epoch: s.epoch.0.load(Ordering::SeqCst),
            batch_epoch: (h >> 32) as u32,
            claimed: (h & 65535) as u16,
            jobs: ((h >> 16) & 65535) as u16,
            done: s.done.0.load(Ordering::SeqCst),
            parked: s.parked.0.load(Ordering::SeqCst),
            sleeping: s.sleepers.0.load(Ordering::SeqCst),
            // SAFETY: as owned_bytes: a plain read of `mode` while the host cannot hold &mut self; workers never
            // write it.
            mode: unsafe { (*s.batch.get()).mode },
            workers: s.states.iter().map(|s| s.load(Ordering::SeqCst)).collect(),
            host: s.host.load(Ordering::SeqCst),
            host_for_ms: now_ms() - s.host_ms.load(Ordering::SeqCst),
        }
    }
    pub(super) fn phase(&mut self, mode: u32, tasks: usize, rows: usize, parts: usize) {
        self.shared.wait_parked();
        // SAFETY: all workers parked => host is the only accessor of `batch` until the Release store of `head`.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = mode;
            b.tasks = tasks;
            b.rows = rows;
            b.parts = parts;
        }
        let e = self.shared.open_epoch(tasks);
        if self.host_works {
            self.shared.drain(e, self.shared.n);
        }
        self.shared.wait_done(tasks);
        self.shared.wait_parked();
        self.shared.state(self.shared.n, -10);
    }
    pub(super) fn load(&mut self, jobs: &[Job], format: Option<NativeFormat>) -> Result<()> {
        self.shared.wait_parked();
        // SAFETY: all workers parked => exclusive access to `batch`.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.jobs.clear();
            b.jobs.try_reserve(jobs.len()).map_err(|_| Error::Allocation)?;
            b.jobs.extend_from_slice(jobs);
            b.format = format;
        }
        Ok(())
    }
    pub(super) fn clear(&mut self) {
        // SAFETY: only called after the phase barriers (workers parked) or before any publication.
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.jobs.clear();
            b.format = None;
            b.mode = 0;
        }
    }
    pub(super) fn whole(&mut self, jobs: &[Job]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() > 65535 {
            return Err(Error::Shape);
        }
        let a = Instant::now();
        self.load(jobs, None)?;
        if self.shared.n == 1 {
            self.execute_inline(jobs.len());
        } else {
            self.whole_published(jobs.len(), a);
        }
        self.clear();
        Ok(())
    }
    /// The single-worker path: the host computes every whole expert itself with the scratch of worker 0.
    fn execute_inline(&self, count: usize) {
        for i in 0..count {
            // SAFETY: n==1 and load() saw the lone worker parked; nothing is published here, so it stays parked and
            // scratch[0] is host-only. mode is 0 (clear() after every operation).
            unsafe {
                self.shared.execute(i, 0);
            }
        }
    }
    /// Mode 0 over `count` loaded jobs through the workers; `a` is the instant `whole` started, for the phase timing.
    fn whole_published(&mut self, count: usize, a: Instant) {
        let b = Instant::now();
        // SAFETY: load() above waited for all workers to park.
        unsafe {
            let batch = &mut *self.shared.batch.get();
            batch.mode = 0;
            batch.tasks = count;
        }
        let epoch = self.shared.open_epoch(count);
        if self.host_works {
            self.shared.drain(epoch, self.shared.n);
        }
        self.shared.wait_done(count);
        let c = Instant::now();
        self.shared.wait_parked();
        self.shared.state(self.shared.n, -10);
        let d = Instant::now();
        self.phase[0] += (b - a).as_secs_f64() * 1000.0;
        self.phase[1] += (c - b).as_secs_f64() * 1000.0;
        self.phase[2] += (d - c).as_secs_f64() * 1000.0;
    }
    pub fn run(&mut self, jobs: &mut [PlanarJob<'_>]) -> Result<()> {
        let mut headers = Vec::new();
        headers.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
        for j in jobs {
            headers.push(planar_header(j)?);
        }
        self.whole(&headers)
    }
    pub fn run_split(&mut self, jobs: &mut [PlanarJob<'_>]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() > 16 || self.shared.n == 1 || super::super::rust_legacy::oracle_q8_zero_enabled() {
            return self.run(jobs);
        }
        let t = Instant::now();
        let mut headers = [Job::default(); 16];
        for (i, j) in jobs.iter_mut().enumerate() {
            headers[i] = planar_header(j)?;
        }
        self.split_loaded(&headers[..jobs.len()], t)
    }
    /// The two-phase split of at most 16 single-token jobs: gate/up rows, requantization of the hidden rows, down rows.
    /// `t` is the instant the caller started, for the `phase[1]` timing.
    pub(super) fn split_loaded(&mut self, jobs: &[Job], t: Instant) -> Result<()> {
        let n = jobs.len();
        self.load(jobs, None)?;
        let parts = (3 * (self.shared.n + usize::from(self.host_works))).div_ceil(n).max(1);
        if n.checked_mul(parts).is_none_or(|v| v > 65535) {
            self.clear();
            return Err(Error::Shape);
        }
        self.phase(1, n * parts, n * FF, parts);
        self.requantize_singles(n)?;
        self.phase(2, n * parts, n * H, parts);
        self.clear();
        self.phase[1] += t.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
    /// Quantizes the hidden rows of the first `n` single-split cells; the first failure clears the batch and returns.
    fn requantize_singles(&mut self, n: usize) -> Result<()> {
        // SAFETY: phase() returned => done AND parked; e < n <= 16 = single.len().
        unsafe {
            for e in 0..n {
                let z = &mut *self.shared.single[e].get();
                if let Err(error) = z.a2.quantize(&z.ff) {
                    self.clear();
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

/// True when the job has the shape and the CPU support of the legacy planar Q2 path.
fn check_planar_shape(j: &PlanarJob<'_>) -> bool {
    j.blob.len() == super::super::rust_legacy::BLOB
        && j.output.len() == H
        && j.activation.0.nchunks == 80
        && super::super::rust_legacy::legacy_supported()
}

/// The job header of one planar job, or `Shape` when it is not admitted by the legacy Q2 path.
fn planar_header(j: &mut PlanarJob<'_>) -> Result<Job> {
    if !check_planar_shape(j) {
        return Err(Error::Shape);
    }
    let mut h = Job { blob: j.blob.as_ptr(), len: j.blob.len(), nt: 1, ..Job::default() };
    h.a[0] = j.activation;
    h.out[0] = j.output.as_mut_ptr();
    Ok(h)
}
