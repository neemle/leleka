//! Closed Rust replacement for the former C++ miss ABI.
//! Owned jobs remain alive until every real worker joins on any uncertain error.
use super::{PreparedJob,Result,Error};
pub(super) struct NativePool {pool:Option<super::rust_pool::NativePool>}
impl NativePool {
 pub(super) fn new(workers:i32)->Result<Self>{Ok(Self{pool:Some(super::rust_pool::NativePool::new(workers)?)})}
 pub(super) fn workers(&self)->Result<usize>{self.pool.as_ref().ok_or(Error::Closed)?.workers()}
 pub(super) fn compute_batch(&mut self,jobs:&mut [PreparedJob])->Result<()> {
  let pool=self.pool.as_mut().ok_or(Error::Closed)?;
  match std::panic::catch_unwind(std::panic::AssertUnwindSafe(||pool.compute_batch(jobs))) {
   Ok(result)=>result,
   Err(_)=>{drop(self.pool.take());Err(Error::NativeFailure)}
  }
 }
}
