//! Closed Rust replacement for the former C++ miss ABI.
//! Owned jobs remain alive until every real worker joins on any uncertain error.
use super::{Error, PreparedJob, Result};
pub(super) struct NativePool {
    pool: Option<super::rust_pool::NativePool>,
}
impl NativePool {
    pub(super) fn new(workers: i32) -> Result<Self> {
        Ok(Self { pool: Some(super::rust_pool::NativePool::new(workers)?) })
    }
    pub(super) fn workers(&self) -> Result<usize> {
        self.pool.as_ref().ok_or(Error::Closed)?.workers()
    }
    pub(super) fn take_trace(&mut self) -> Vec<super::rust_pool::PhaseTrace> {
        self.pool.as_mut().map(super::rust_pool::NativePool::take_trace).unwrap_or_default()
    }
    pub(super) fn take_timing(&mut self) -> Option<[f64; super::rust_pool::TIMING_STAGES]> {
        self.pool.as_mut().and_then(super::rust_pool::NativePool::take_timing)
    }
    /// A caught panic drops (stops and joins) the native pool before returning, so no worker can still
    /// touch the borrowed group afterwards; the pool is then closed.
    pub(super) fn compute_borrowed(
        &mut self,
        gu: i32,
        down: i32,
        group: &super::BorrowedGroup<'_>,
        out: &mut [f32],
    ) -> Result<()> {
        let pool = self.pool.as_mut().ok_or(Error::Closed)?;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.compute_borrowed(gu, down, group, out))) {
            Ok(result) => result,
            Err(_) => {
                drop(self.pool.take());
                Err(Error::NativeFailure)
            }
        }
    }
    pub(super) fn prefetch_borrowed(
        &mut self,
        gu: i32,
        down: i32,
        experts: &[super::BorrowedExpert<'_>],
    ) -> Result<()> {
        let pool = self.pool.as_mut().ok_or(Error::Closed)?;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.prefetch_borrowed(gu, down, experts))) {
            Ok(result) => result,
            Err(_) => {
                drop(self.pool.take());
                Err(Error::NativeFailure)
            }
        }
    }
    pub(super) fn compute_batch(&mut self, jobs: &mut [PreparedJob]) -> Result<()> {
        let pool = self.pool.as_mut().ok_or(Error::Closed)?;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.compute_batch(jobs))) {
            Ok(result) => result,
            Err(_) => {
                drop(self.pool.take());
                Err(Error::NativeFailure)
            }
        }
    }
}
