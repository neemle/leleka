//! Methods of `OriginalMtpFullForward`: `gr_weight`, `final_gr`, `final_gr_native`, `final_gr_native_tail` and 4 more.
//! Split out of `matrix_vector_buffers_and_shape` to keep its files under the line limit.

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
        let xn = p.scalar.address(7, p.scalar.max_t * 40960)?;
        let lo = p.scalar.address(8, p.scalar.max_t * 1280)?;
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
        push(
            v,
            7,
            0,
            LaunchShape::new([4, 1, 1], [1024, 1, 1], 0),
            vec![F::U64(p.r), F::U64(wa(12)?), F::U64(xn), F::I32(2560), F::F32(1e-6)],
        )?;
        self.mmvf(
            v,
            MatVecBuffers { input: xn, weights: wa(13)?, output: lo },
            MatVecShape { columns: 10240, rows: 320 },
        )?;
        push(v, 8, 0, LaunchShape::new([2, 1, 1], [256, 1, 1], 0), vec![F::U64(lo), F::I32(320), F::F32(0.25)])?;
        self.final_gr_native_tail(v, xn, lo)
    }
    fn final_gr_native_tail(&self, v: &mut Vec<FullCommand>, xn: u64, lo: u64) -> Result<()> {
        let a = |i| self.inner.address(i);
        self.mmvf(
            v,
            MatVecBuffers { input: lo, weights: self.gr_weight(14)?, output: a(25)? },
            MatVecShape { columns: 320, rows: 10240 },
        )?;
        push(
            v,
            8,
            1,
            LaunchShape::new([10, 1, 1], [256, 1, 1], 0),
            vec![F::U64(xn), F::U64(a(25)?), F::U64(a(24)?), F::I32(2560), F::I32(4), F::F32(0.25)],
        )
    }
    /// Staged GR kernel 1: the input norm.
    fn final_gr_norm(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>, fp: bool, xn: u64) -> Result<()> {
        push(
            v,
            9,
            if fp { 1 } else { 2 },
            LaunchShape::new([4, 1, 1], [256, 1, 1], 0),
            vec![
                F::U64(p.r),
                F::U64(self.gr_weight(12)?),
                F::F32(1e-6),
                F::I32(2560),
                F::U64(xn),
                F::U64(self.inner.address(25)?),
            ],
        )
    }
    /// Staged GR kernel 2: the 320-column projection.
    fn final_gr_down(&self, v: &mut Vec<FullCommand>, fp: bool, (xn, lo): (u64, u64)) -> Result<()> {
        let a = |i| self.inner.address(i);
        push(
            v,
            9,
            if fp { 3 } else { 4 },
            LaunchShape::new([320, 1, 1], [256, 1, 1], 0),
            vec![
                F::U64(if fp { xn } else { a(25)? }),
                F::U64(self.gr_weight(13)?),
                F::I32(10240),
                F::I32(320),
                F::I32(4),
                F::U64(if fp { lo } else { a(26)? }),
            ],
        )
    }
    /// Staged GR kernel 3: the 1280-column projection.
    fn final_gr_up(&self, v: &mut Vec<FullCommand>, fp: bool, (xn, lo): (u64, u64)) -> Result<()> {
        let a = |i| self.inner.address(i);
        push(
            v,
            9,
            if fp { 5 } else { 6 },
            LaunchShape::new([1280, 1, 1], [256, 1, 1], 0),
            vec![
                F::U64(if fp { lo } else { a(26)? }),
                F::U64(self.gr_weight(14)?),
                F::U64(xn),
                F::I32(10240),
                F::I32(320),
                F::U64(a(25)?),
            ],
        )
    }
    /// Staged GR kernel 4: the 4-way reduction.
    fn final_gr_reduce(&self, v: &mut Vec<FullCommand>) -> Result<()> {
        let a = |i| self.inner.address(i);
        push(
            v,
            9,
            7,
            LaunchShape::new([10, 1, 1], [256, 1, 1], 0),
            vec![F::U64(a(25)?), F::I32(2560), F::I32(4), F::U64(a(24)?)],
        )
    }
}
