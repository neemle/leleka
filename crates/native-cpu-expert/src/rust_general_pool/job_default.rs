//! Defaults of the pool's raw job and scratch types, the Send/Sync claim for Shared with its safety argument,
//! and small helpers: fallible zeroed allocation, the GPU-wait release hook and a process-relative millisecond clock.

use super::{
    Error, FF, Instant, Job, OnceLock, PlanarActivation, RELEASE_GPU_WAITS, Result, Shared, SingleSplit, Split,
    UnsafeCell,
};

impl Default for Job {
    fn default() -> Self {
        Self {
            blob: std::ptr::null(),
            len: 0,
            nt: 0,
            a: [std::ptr::null(); 8],
            na: [std::ptr::null(); 8],
            out: [std::ptr::null_mut(); 8],
        }
    }
}
impl Default for Split {
    fn default() -> Self {
        Self { ff: [[0.0; FF]; 8], a2: std::array::from_fn(|_| PlanarActivation::default()), hq: [[0; 1024]; 8] }
    }
}
impl Default for SingleSplit {
    fn default() -> Self {
        Self { ff: [0.0; FF], a2: PlanarActivation::default() }
    }
}
// SAFETY: immutable batch publication is release/acquire. Tagged CAS grants one
// disjoint row interval or whole expert. Scratch index belongs to worker/host.
// Host mutation occurs only after both completion and all worker park barriers.
// `batch.jobs` holds raw pointers into CALLER memory; they are cleared (`clear`) or dead before every return, and a
// worker panic is turned into abort (catch_unwind in `new`). The host-thread drain is NOT unwind-guarded here: a host
// panic inside `execute` would leave workers writing caller memory, which is why every extent is validated first.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}
pub(super) fn alloc_with<T>(n: usize, make: impl FnMut() -> T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize_with(n, make);
    Ok(v)
}
pub(super) fn cells<T: Default>(n: usize) -> Result<Vec<UnsafeCell<T>>> {
    alloc_with(n, || UnsafeCell::new(T::default()))
}
pub fn install_release_gpu_waits(callback: fn()) -> Result<()> {
    RELEASE_GPU_WAITS.set(callback).map_err(|_| Error::Shape)
}
pub(super) fn now_ms() -> i64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis().min(i64::MAX as u128) as i64
}
