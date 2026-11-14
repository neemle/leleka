//! Default values of the native pool's plain data (activation, scratch, job, split buffers), the unsafe Send/Sync
//! contract of the shared epoch state, the finite-float scan all_finite and the fallible Vec allocator.

use super::{ActQ, Error, FF, Job, MAX_ROWS, NativeAct, Q8K, Result, Scratch, Shared, SingleSplit};

impl Default for NativeAct {
    fn default() -> Self {
        Self { q: [Q8K::default(); 10], padding: [0; 1176] }
    }
}
impl Default for Scratch {
    fn default() -> Self {
        Self { a1: ActQ::default(), a2: ActQ::default(), ff: [0.0; FF] }
    }
}
impl Default for Job {
    fn default() -> Self {
        Self {
            gate: std::ptr::null(),
            up: std::ptr::null(),
            down: std::ptr::null(),
            rows: 0,
            act: [std::ptr::null(); MAX_ROWS],
            output: [std::ptr::null_mut(); MAX_ROWS],
            nact: [std::ptr::null(); MAX_ROWS],
        }
    }
}
impl Default for SingleSplit {
    fn default() -> Self {
        Self { ff: [0.0; FF], a2: ActQ::default() }
    }
}
// SAFETY: epoch release publishes immutable batch/operands. Every successful
// epoch-tagged CAS claims a disjoint global row interval. No row is accessed by
// another claim. Host mutates batch/activation storage only after done AND parked.
// Both waits are required: a delayed sleeper carries its OLD epoch into claim.
// `batch.jobs` holds raw pointers into CALLER memory that dangle between calls; they are dereferenced only after a
// successful claim of the epoch that published them, and `done == tasks` then `parked == n` precede every return.
// A panicking host is caught by ffi::NativePool, which drops (stops + joins) this pool before the borrows end; a
// panicking worker never reaches `done`, so the host aborts after 60 s instead of returning to the caller.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}
/// `!any(|v| !v.is_finite())` as a branch-free exponent fold that vectorizes (`LELEKA_Q8K=legacy` keeps the
/// element-wise scan).
pub(super) fn all_finite(v: &[f32]) -> bool {
    if !super::super::rust_quant::q8k_fast() {
        return !v.iter().any(|x| !x.is_finite());
    }
    let mut bad = 0u32;
    for c in v.chunks(256) {
        let mut m = 0u32;
        for x in c {
            m |= u32::from(x.to_bits() & 0x7f80_0000 == 0x7f80_0000);
        }
        bad |= m;
    }
    bad == 0
}
pub(super) fn allocated<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize_with(n, T::default);
    Ok(v)
}
