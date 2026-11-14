//! NativePool::compute_borrowed: runs a whole borrowed expert group straight into the caller's output rows after
//! validating shapes, extents and distinct output rows, and checking outputs finite; also stops workers on Drop.

use super::{Error, H, Instant, MAX_JOBS, MAX_ROWS, NativeFmt, NativePool, Ordering, Result, all_finite};

impl NativePool {
    /// Shape, extent, destination and bounds checks of a whole borrowed group before anything is quantized or
    /// published: every `(token, slot)` pair names a distinct output row. Returns which tokens are used.
    fn validate_group(
        f: &NativeFmt,
        group: &super::super::BorrowedGroup<'_>,
        out_len: usize,
    ) -> Result<[bool; MAX_ROWS]> {
        let (ntok, out_rows) = Self::group_shape(group, out_len)?;
        let stride = group.stride;
        let mut written = [0u64; super::super::MAX_OUT_ROWS / 64];
        let mut used = [false; MAX_ROWS];
        for x in group.experts {
            Self::check_expert(f, x)?;
            for &(token, slot) in x.pairs {
                if token >= ntok || slot >= stride {
                    return Err(Error::Shape);
                }
                Self::claim_row(&mut written, token, slot, stride, out_rows)?;
                used[token] = true;
            }
        }
        Ok(used)
    }
    /// Token and output row counts of a borrowed group, or a shape error for an unusable layout.
    fn group_shape(group: &super::super::BorrowedGroup<'_>, out_len: usize) -> Result<(usize, usize)> {
        let (experts, tokens) = (group.experts, group.tokens);
        if !(1..=MAX_JOBS).contains(&experts.len())
            || tokens.len() % H != 0
            || !(1..=MAX_ROWS).contains(&(tokens.len() / H))
            || group.stride == 0
            || out_len % H != 0
        {
            return Err(Error::Shape);
        }
        let out_rows = out_len / H;
        if out_rows > super::super::MAX_OUT_ROWS {
            return Err(Error::Shape);
        }
        Ok((tokens.len() / H, out_rows))
    }
    /// Extents of one borrowed expert's matrices and pair count.
    fn check_expert(f: &NativeFmt, x: &super::super::BorrowedExpert<'_>) -> Result<()> {
        if x.gate.len() != f.up_off
            || x.up.len() != f.up_off
            || x.down.len() != f.bytes - f.down_off
            || !(1..=MAX_ROWS).contains(&x.pairs.len())
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
    /// Mark output row `token * stride + slot` as written; an overflow, out-of-range or repeated row is a shape error.
    fn claim_row(written: &mut [u64], token: usize, slot: usize, stride: usize, out_rows: usize) -> Result<()> {
        let row = token.checked_mul(stride).and_then(|r| r.checked_add(slot)).ok_or(Error::Shape)?;
        if row >= out_rows || written[row / 64] >> (row % 64) & 1 != 0 {
            return Err(Error::Shape);
        }
        written[row / 64] |= 1 << (row % 64);
        Ok(())
    }
    /// Every output row the group's pairs wrote is finite.
    fn check_group_outputs(group: &super::super::BorrowedGroup<'_>, out: &[f32]) -> Result<()> {
        for x in group.experts {
            for &(token, slot) in x.pairs {
                let at = (token * group.stride + slot) * H;
                if !all_finite(&out[at..at + H]) {
                    return Err(Error::NonFinite);
                }
            }
        }
        Ok(())
    }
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
        // Validate the ENTIRE group (extents, pair bounds, disjoint destinations, finite inputs) first.
        let used = Self::validate_group(&f, group, out.len())?;
        if !all_finite(group.tokens) {
            return Err(Error::NonFinite);
        }
        self.shared.wait_parked();
        // SAFETY: all workers parked; the borrowed matrices, tokens and `out` outlive this call, which returns
        // only after both phases finished and the workers parked again. Destinations are pairwise disjoint rows.
        unsafe {
            self.shared.quantize_tokens(f, group.tokens, &used);
            self.shared.describe_borrowed(f, group.experts, group.stride, out.as_mut_ptr());
        }
        self.lap_since(t_pre, 0);
        self.run_published(f, group.experts.len());
        let t_post = self.timing.is_some().then(Instant::now);
        Self::check_group_outputs(group, out)?;
        self.lap_since(t_post, 12);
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
