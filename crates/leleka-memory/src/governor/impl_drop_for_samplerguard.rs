//! Moved out of the parent module by STRA-338: impl Drop_for_SamplerGuard.

#[allow(unused_imports)]
use super::*;


impl Drop for SamplerGuard {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
