//! Moved out of the parent module by STRA-338: impl NativePool (2), impl Drop_for_NativePool.

use super::borrowed_group::{admit_group, describe_expert, quantize_tokens, validate_group_output};
#[allow(unused_imports)]
use super::*;

impl NativePool {
    /// One whole group straight from borrowed encoded matrices into the caller output rows: a single
    /// two-phase dispatch, no copy of expert bytes or activations. Every borrow ends before this returns;
    /// the caller holds `group` and `out` exclusively for the call. `out` row `token * stride + slot` of
    /// each pair receives that expert row; the pairs of all experts must name distinct rows.
    pub fn compute_borrowed(
        &mut self,
        gu: i32,
        down: i32,
        group: &super::super::BorrowedGroup<'_>,
        out: &mut [f32],
    ) -> Result<()> {
        let t_pre = self.timing.is_some().then(Instant::now);
        let f = NativeFmt::new(gu, down)?;
        let used = admit_group(&f, group, out.len())?;
        if !all_finite(group.tokens) {
            return Err(Error::NonFinite);
        }
        self.shared.wait_parked();
        // SAFETY: all workers parked; the borrowed matrices, tokens and `out` outlive this call, which returns
        // only after both phases finished and the workers parked again. Destinations are pairwise disjoint rows.
        unsafe {
            self.load_group(f, group, &used, out);
        }
        if let (Some(t), Some(acc)) = (t_pre, self.timing.as_mut()) {
            acc[0] += t.elapsed().as_secs_f64() * 1e3;
        }
        self.run_published(f, group.experts.len());
        let t_post = self.timing.is_some().then(Instant::now);
        validate_group_output(group, out)?;
        if let (Some(t), Some(acc)) = (t_post, self.timing.as_mut()) {
            acc[12] += t.elapsed().as_secs_f64() * 1e3;
        }
        Ok(())
    }
    /// Quantizes the used tokens once and describes every expert of the group in the batch.
    ///
    /// # Safety
    /// As the `unsafe` block of `compute_borrowed`.
    unsafe fn load_group(
        &mut self,
        f: NativeFmt,
        group: &super::super::BorrowedGroup<'_>,
        used: &[bool; MAX_ROWS],
        out: &mut [f32],
    ) {
        unsafe {
            let ta = &mut *self.shared.tok_act[0].get();
            let tn = &mut *self.shared.tok_nact[0].get();
            quantize_tokens(&f, group.tokens, used, ta, tn);
            let b = &mut *self.shared.batch.get();
            b.format = f;
            b.count = group.experts.len();
            let base = out.as_mut_ptr();
            for (e, x) in group.experts.iter().enumerate() {
                b.jobs[e] = describe_expert(x, ta, tn, base, group.stride);
            }
        }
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
