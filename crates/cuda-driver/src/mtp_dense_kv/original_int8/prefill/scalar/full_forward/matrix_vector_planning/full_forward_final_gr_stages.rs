//! Command recording for the final GR block of the MTP draft step: the native fused path, or the staged path of
//! norm, 320-column projection, 1280-column projection and 4-way reduction kernels.

use super::{
    Error, F, ForwardPrefix, FullCommand, LaunchShape, MatVecBuffers, MatVecShape, OriginalMtpFullForward,
    OriginalMtpFullPolicy, Result, push,
};

impl OriginalMtpFullForward<'_> {
    /// Device address of retained weight role `i`.
    pub(in super::super) fn gr_weight(&self, i: usize) -> Result<u64> {
        self.inner.weights.roles[i].handle.ok_or(Error::ContextPoisoned).map(|h| h.qwen_address())
    }
    pub(in super::super) fn final_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let s = self.shape();
        let xn = p.scalar.address(7, p.scalar.max_t * 4 * s.hc_width())?;
        let lo = p.scalar.address(8, p.scalar.max_t * 4 * s.hc_lr)?;
        if policy.native_final_gr {
            self.final_gr_native(v, p, xn, lo)?;
        } else {
            let fp = policy.fp32_final_gr;
            self.final_gr_norm(v, p, fp, xn)?;
            self.final_gr_down(v, fp, (xn, lo))?;
            self.final_gr_up(v, fp, (xn, lo))?;
            self.final_gr_reduce(v)?;
        }
        Ok(())
    }
    fn final_gr_native(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>, xn: u64, lo: u64) -> Result<()> {
        let wa = |i: usize| self.gr_weight(i);
        let s = *self.shape();
        push(
            v,
            7,
            0,
            LaunchShape::new([s.hc as u32, 1, 1], [1024, 1, 1], 0),
            vec![F::U64(p.r), F::U64(wa(12)?), F::U64(xn), F::I32(s.n as i32), F::F32(1e-6)],
        )?;
        self.mmvf(
            v,
            MatVecBuffers { input: xn, weights: wa(13)?, output: lo },
            MatVecShape { columns: s.hc_width(), rows: s.hc_lr },
        )?;
        let grid = LaunchShape::new([s.hc_lr.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0);
        push(v, 8, 0, grid, vec![F::U64(lo), F::I32(s.hc_lr as i32), F::F32(0.25)])?;
        self.final_gr_native_tail(v, xn, lo)
    }
    fn final_gr_native_tail(&self, v: &mut Vec<FullCommand>, xn: u64, lo: u64) -> Result<()> {
        let a = |i| self.inner.address(i);
        let s = *self.shape();
        self.mmvf(
            v,
            MatVecBuffers { input: lo, weights: self.gr_weight(14)?, output: a(25)? },
            MatVecShape { columns: s.hc_lr, rows: s.hc_width() },
        )?;
        push(
            v,
            8,
            1,
            LaunchShape::new([(s.n / 256) as u32, 1, 1], [256, 1, 1], 0),
            vec![F::U64(xn), F::U64(a(25)?), F::U64(a(24)?), F::I32(s.n as i32), F::I32(s.hc as i32), F::F32(0.25)],
        )
    }
    /// Staged GR kernel 1: the input norm.
    fn final_gr_norm(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>, fp: bool, xn: u64) -> Result<()> {
        let s = *self.shape();
        push(
            v,
            9,
            if fp { 1 } else { 2 },
            LaunchShape::new([s.hc as u32, 1, 1], [256, 1, 1], 0),
            vec![
                F::U64(p.r),
                F::U64(self.gr_weight(12)?),
                F::F32(1e-6),
                F::I32(s.n as i32),
                F::U64(xn),
                F::U64(self.inner.address(25)?),
            ],
        )
    }
    /// Staged GR kernel 2: the 320-column projection.
    fn final_gr_down(&self, v: &mut Vec<FullCommand>, fp: bool, (xn, lo): (u64, u64)) -> Result<()> {
        let a = |i| self.inner.address(i);
        let s = *self.shape();
        push(
            v,
            9,
            if fp { 3 } else { 4 },
            LaunchShape::new([s.hc_lr as u32, 1, 1], [256, 1, 1], 0),
            vec![
                F::U64(if fp { xn } else { a(25)? }),
                F::U64(self.gr_weight(13)?),
                F::I32(s.hc_width() as i32),
                F::I32(s.hc_lr as i32),
                F::I32(s.hc as i32),
                F::U64(if fp { lo } else { a(26)? }),
            ],
        )
    }
    /// Staged GR kernel 3: the 1280-column projection.
    fn final_gr_up(&self, v: &mut Vec<FullCommand>, fp: bool, (xn, lo): (u64, u64)) -> Result<()> {
        let a = |i| self.inner.address(i);
        let s = *self.shape();
        push(
            v,
            9,
            if fp { 5 } else { 6 },
            LaunchShape::new([self.extents().final_gr_up_blocks as u32, 1, 1], [256, 1, 1], 0),
            vec![
                F::U64(if fp { lo } else { a(26)? }),
                F::U64(self.gr_weight(14)?),
                F::U64(xn),
                F::I32(s.hc_width() as i32),
                F::I32(s.hc_lr as i32),
                F::U64(a(25)?),
            ],
        )
    }
    /// Staged GR kernel 4: the 4-way reduction.
    fn final_gr_reduce(&self, v: &mut Vec<FullCommand>) -> Result<()> {
        let a = |i| self.inner.address(i);
        let s = *self.shape();
        push(
            v,
            9,
            7,
            LaunchShape::new([self.extents().final_gr_reduce_blocks as u32, 1, 1], [256, 1, 1], 0),
            vec![F::U64(a(25)?), F::I32(s.n as i32), F::I32(s.hc as i32), F::U64(a(24)?)],
        )
    }
}
