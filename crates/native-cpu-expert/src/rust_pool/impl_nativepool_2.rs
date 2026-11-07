//! Moved out of the parent module by STRA-338: impl NativePool (2), impl Drop_for_NativePool.

#[allow(unused_imports)]
use super::*;

impl NativePool {
    /// One whole group straight from borrowed encoded matrices into the caller's output rows: a single
    /// two-phase dispatch, no copy of expert bytes or activations. Every borrow ends before this returns;
    /// the caller holds `group` and `out` exclusively for the call. `out` row `token * stride + slot` of
    /// each pair receives that expert's row; the pairs of all experts must name distinct rows.
    pub fn compute_borrowed(
        &mut self,
        gu: i32,
        down: i32,
        group: &super::super::BorrowedGroup<'_>,
        out: &mut [f32],
    ) -> Result<()> {
        let t_pre = self.timing.is_some().then(Instant::now);
        let f = NativeFmt::new(gu, down)?;
        let experts = group.experts;
        let tokens = group.tokens;
        let stride = group.stride;
        if !(1..=MAX_JOBS).contains(&experts.len())
            || tokens.len() % H != 0
            || !(1..=MAX_ROWS).contains(&(tokens.len() / H))
            || stride == 0
            || out.len() % H != 0
        {
            return Err(Error::Shape);
        }
        let ntok = tokens.len() / H;
        let out_rows = out.len() / H;
        if out_rows > super::super::MAX_OUT_ROWS {
            return Err(Error::Shape);
        }
        // Validate the ENTIRE group (extents, pair bounds, disjoint destinations, finite inputs) first.
        let mut written = [0u64; super::super::MAX_OUT_ROWS / 64];
        let mut used = [false; MAX_ROWS];
        for x in experts {
            if x.gate.len() != f.up_off
                || x.up.len() != f.up_off
                || x.down.len() != f.bytes - f.down_off
                || !(1..=MAX_ROWS).contains(&x.pairs.len())
            {
                return Err(Error::Shape);
            }
            for &(token, slot) in x.pairs {
                if token >= ntok || slot >= stride {
                    return Err(Error::Shape);
                }
                let row = token.checked_mul(stride).and_then(|r| r.checked_add(slot)).ok_or(Error::Shape)?;
                if row >= out_rows || written[row / 64] >> (row % 64) & 1 != 0 {
                    return Err(Error::Shape);
                }
                written[row / 64] |= 1 << (row % 64);
                used[token] = true;
            }
        }
        if !all_finite(tokens) {
            return Err(Error::NonFinite);
        }
        self.shared.wait_parked();
        // SAFETY: all workers parked; the borrowed matrices, tokens and `out` outlive this call, which returns
        // only after both phases finished and the workers parked again. Destinations are pairwise disjoint rows.
        unsafe {
            let ta = &mut *self.shared.tok_act[0].get();
            let tn = &mut *self.shared.tok_nact[0].get();
            for t in (0..ntok).filter(|&t| used[t]) {
                let x = &tokens[t * H..(t + 1) * H];
                if f.gu == 42 {
                    if dispatch().avx512 {
                        super::super::rust_quant::q8_one_avx512(x, &mut ta[t]);
                    } else {
                        super::super::rust_quant::q8_one_avx2(x, &mut ta[t]);
                    }
                } else if super::super::rust_quant::q8k_fast() {
                    super::super::rust_quant::q8_k_avx2(x, &mut tn[t].q);
                } else {
                    super::super::rust_quant::q8_k(x, &mut tn[t].q);
                }
            }
            let b = &mut *self.shared.batch.get();
            b.format = f;
            b.count = experts.len();
            let base = out.as_mut_ptr();
            for (e, x) in experts.iter().enumerate() {
                b.jobs[e] = Job {
                    gate: x.gate.as_ptr(),
                    up: x.up.as_ptr(),
                    down: x.down.as_ptr(),
                    rows: x.pairs.len() as i32,
                    ..Job::default()
                };
                for (t, &(token, slot)) in x.pairs.iter().enumerate() {
                    b.jobs[e].act[t] = ta.as_ptr().add(token);
                    b.jobs[e].nact[t] = tn.as_ptr().add(token).cast();
                    b.jobs[e].output[t] = base.add((token * stride + slot) * H);
                }
            }
        }
        if let (Some(t), Some(acc)) = (t_pre, self.timing.as_mut()) {
            acc[0] += t.elapsed().as_secs_f64() * 1e3;
        }
        self.run_published(f, experts.len());
        let t_post = self.timing.is_some().then(Instant::now);
        for x in experts {
            for &(token, slot) in x.pairs {
                let at = (token * stride + slot) * H;
                if !all_finite(&out[at..at + H]) {
                    return Err(Error::NonFinite);
                }
            }
        }
        if let (Some(t), Some(acc)) = (t_post, self.timing.as_mut()) {
            acc[12] += t.elapsed().as_secs_f64() * 1e3;
        }
        Ok(())
    }
}
impl Drop for NativePool {
    fn drop(&mut self) {
        self.shared.stop.0.store(true, Ordering::Release);
        self.shared.publish();
        for t in self.workers.drain(..) {
            let _ = t.join();
        }
    }
}
