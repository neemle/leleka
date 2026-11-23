//! Shared pool state helpers: a spin wait for workers to finish (with a stall report after 60 s) and the requantization
//! of every lane's gate/up output into the down-phase activation, for native and planar formats.

use super::{Duration, Instant, Job, NativeFormat, Ordering, Result, Shared, Split};

impl Shared {
    pub(super) fn wait_done(&self, n: usize) {
        self.state(self.n, -12);
        let mut spins = 0u32;
        let mut seen = 0;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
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
    /// Requantize the phase-1 gate/up outputs of every lane of `jobs` for the down phase.
    ///
    /// # Safety
    /// Done AND parked (no worker touches `split`); `jobs.len() <= split.len()` and each `nt <= 8`.
    pub(super) unsafe fn quantize_lanes(&self, jobs: &[Job], fmt: Option<&NativeFormat>) -> Result<()> {
        for (e, job) in jobs.iter().enumerate() {
            let s = unsafe { &mut *self.split[e].get() };
            for t in 0..job.nt {
                match fmt {
                    Some(f) => unsafe { quantize_native_lane(s, t, f) },
                    None => s.a2[t].quantize(&s.ff[t])?,
                }
            }
        }
        Ok(())
    }
}

/// Native-format lane `t`: Q2 down rows use the Q8 one-block quantizer, other kinds the raw GGML quantizer.
///
/// # Safety
/// `t < 8`; the Q8 and raw quantizers need their destination sized for one lane (guaranteed by `Split`).
unsafe fn quantize_native_lane(s: &mut Split, t: usize, f: &NativeFormat) {
    unsafe {
        if f.down.original_id() == 42 {
            let a = &mut s.a2[t].0;
            if super::super::rust_simd::dispatch().avx512 {
                super::super::rust_quant::q8_one_avx512(&s.ff[t], a);
            } else {
                super::super::rust_quant::q8_one_avx2(&s.ff[t], a);
            }
        } else {
            super::super::rust_ggml::quantize_raw(f.down, &s.ff[t], &mut s.hq[t]);
        }
    }
}
