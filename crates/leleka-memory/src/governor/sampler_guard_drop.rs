//! Implements `Drop for SamplerGuard`.
//! Split out of `governor` to keep its files under the line limit.

use super::{Ordering, SamplerGuard};

impl Drop for SamplerGuard {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
