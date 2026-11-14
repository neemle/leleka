//! `Drop for SamplerGuard`: stops the sampler thread when the guard goes out of scope.
//! A file of its own so the thread lifecycle is not mixed into the report code.

use super::{Ordering, SamplerGuard};

impl Drop for SamplerGuard {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
