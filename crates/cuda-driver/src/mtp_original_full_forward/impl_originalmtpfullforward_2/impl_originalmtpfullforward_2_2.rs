//! Moved out of the parent module by STRA-338: impl OriginalMtpFullForward (2).

#[allow(unused_imports)]
use super::*;


impl OriginalMtpFullForward<'_> {
    pub(in super::super) fn finite_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || n > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            0,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(x),
                F::I32(n as i32),
                F::U64(self.inner.address(27)? + (slot * 4) as u64),
            ],
        )
    }
    pub(in super::super) fn q8_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || n % 32 != 0 {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            1,
            [(n / 32).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(x),
                F::I32((n / 32) as i32),
                F::U64(self.inner.address(27)? + (slot * 4) as u64),
            ],
        )
    }
    pub(in super::super) fn quant(&self, v: &mut Vec<FullCommand>, x: u64, q: u64, n: usize) -> Result<()> {
        push(
            v,
            13,
            fixed_entry(13, "head_quant")?,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(x), F::U64(q), F::I32(n as i32)],
        )
    }
    pub(in super::super) fn mmvq(
        &self,
        v: &mut Vec<FullCommand>,
        w: u64,
        q: u64,
        y: u64,
        n: usize,
        out: usize,
    ) -> Result<()> {
        let (name, grid, block, _) =
            head_dispatch::head_dispatch(8, n, out, 1, NativeHeadDispatch::default())?;
        push(
            v,
            13,
            fixed_entry(13, name)?,
            grid,
            block,
            0,
            vec![
                F::U64(w),
                F::U64(q),
                F::U64(y),
                F::I32(n as i32),
                F::I32(out as i32),
            ],
        )
    }
    pub(in super::super) fn mmvf(
        &self,
        v: &mut Vec<FullCommand>,
        x: u64,
        w: u64,
        y: u64,
        n: usize,
        out: usize,
    ) -> Result<()> {
        let b = mmvf_block(n);
        push(
            v,
            6,
            (b / 32 - 1) as usize,
            [out as u32, 1, 1],
            [b, 1, 1],
            0,
            vec![F::U64(x), F::U64(w), F::U64(y), F::I32(n as i32)],
        )
    }
    pub(in super::super) fn mlp_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        bo: u64,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let w = &self.inner.weights.roles;
        let wa = |i: usize| {
            w[i].handle
                .ok_or(Error::ContextPoisoned)
                .map(|h| h.qwen_address())
        };
        let s = p.scalar;
        let xn = s.address(7, s.max_t * 40960)?;
        let mut words = Box::new([0u64; 114]);
        let a = &mut words[..14];
        a[0] = p.r;
        a[1] = p.r;
        a[2] = 1;
        a[3] = bo;
        a[4] = p.inj;
        a[5] = wa(3)?;
        a[6] = wa(4)?;
        a[7] = wa(5)?;
        a[8] = wa(6)?;
        a[9] = u64::from(1e-6f32.to_bits());
        a[10] = s.address(8, s.max_t * 1280)?;
        a[11] = s.address(9, s.max_t * 16)?;
        a[12] = self.inner.address(20)?;
        a[13] = p.mixed;
        words[112] = xn;
        words[113] = 1;
        let args = words;
        // Actual same GR module as prefix, stable by-value arguments. ForwardProgram
        // carries this separate scalar-module command (no reloaded module/math).

        let make = || F::GrMulti(args.clone());
        push(
            v,
            17,
            if policy.gr == OriginalMtpGrVariant::Plain {
                0
            } else {
                1
            },
            [
                1,
                if policy.gr == OriginalMtpGrVariant::Plain {
                    1
                } else {
                    4
                },
                1,
            ],
            [256, 1, 1],
            0,
            vec![make()],
        )?;
        let bytes = if policy.gr == OriginalMtpGrVariant::Staged {
            10240
        } else {
            s.plain_tile * 4
        };
        if s.shared_limit < bytes {
            return Err(Error::InvalidProjectionShape);
        }
        push(
            v,
            17,
            if policy.gr == OriginalMtpGrVariant::Staged {
                2
            } else if s.plain_tile == 1280 {
                4
            } else {
                5
            },
            [41, 1, 1],
            [256, 1, 1],
            bytes as u32,
            vec![make()],
        )?;
        push(v, 17, 3, [160, 1, 1], [256, 1, 1], 0, vec![make()])
    }
}
