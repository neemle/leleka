//! Moved out of the parent module by STRA-338: impl Shared (2).

#[allow(unused_imports)]
use super::*;

impl Shared {
    pub(super) fn wait_done(&self, n: usize) {
        self.state(self.n, -12);
        let mut spins = 0u32;
        let mut seen = 0;
        let mut t = Instant::now();
        loop {
            let d = self.done.0.load(Ordering::Acquire);
            if d >= n as u32 {
                return;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 1023 != 0 {
                continue;
            }
            if spins == 1024 || d != seen {
                t = Instant::now();
                seen = d;
            } else if t.elapsed() > Duration::from_secs(60) {
                self.stall("waiting for jobs to finish");
            }
        }
    }
}
