//! Small command builders of the draft step tail: finiteness and Q8 flag checks, input quantization, the
//! quantized and float matrix-vector launches, and the fused MLP GR kernel launch with its 114 by-value words.

use super::{
    Error, F, ForwardPrefix, FullCommand, LaunchShape, MatVecBuffers, MatVecShape, NativeHeadDispatch,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, Result, TAIL_FLAGS, fixed_entry, mmvf_block,
    push,
};
use crate::native_head_dispatch::head_dispatch;

impl OriginalMtpFullForward<'_> {
    pub(in super::super) fn finite_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || n > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            0,
            LaunchShape::new([n.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            vec![F::U64(x), F::I32(n as i32), F::U64(self.inner.address(27)? + (slot * 4) as u64)],
        )
    }
    pub(in super::super) fn q8_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || !n.is_multiple_of(32) {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            1,
            LaunchShape::new([(n / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            vec![F::U64(x), F::I32((n / 32) as i32), F::U64(self.inner.address(27)? + (slot * 4) as u64)],
        )
    }
    pub(in super::super) fn quant(&self, v: &mut Vec<FullCommand>, x: u64, q: u64, n: usize) -> Result<()> {
        push(
            v,
            13,
            fixed_entry(13, "head_quant")?,
            LaunchShape::new([n.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            vec![F::U64(x), F::U64(q), F::I32(n as i32)],
        )
    }
    pub(in super::super) fn mmvq(
        &self,
        v: &mut Vec<FullCommand>,
        buffers: MatVecBuffers,
        shape: MatVecShape,
    ) -> Result<()> {
        let MatVecBuffers { weights: w, input: q, output: y } = buffers;
        let MatVecShape { columns: n, rows: out } = shape;
        let (name, grid, block, _) = head_dispatch(8, n, out, 1, NativeHeadDispatch::default())?;
        push(
            v,
            13,
            fixed_entry(13, name)?,
            LaunchShape::new(grid, block, 0),
            vec![F::U64(w), F::U64(q), F::U64(y), F::I32(n as i32), F::I32(out as i32)],
        )
    }
    pub(in super::super) fn mmvf(
        &self,
        v: &mut Vec<FullCommand>,
        buffers: MatVecBuffers,
        shape: MatVecShape,
    ) -> Result<()> {
        let MatVecBuffers { input: x, weights: w, output: y } = buffers;
        let MatVecShape { columns: n, rows: out } = shape;
        let b = mmvf_block(n);
        push(
            v,
            6,
            (b / 32 - 1) as usize,
            LaunchShape::new([out as u32, 1, 1], [b, 1, 1], 0),
            vec![F::U64(x), F::U64(w), F::U64(y), F::I32(n as i32)],
        )
    }
    /// The 114 by-value words of the fused MLP GR kernels; the tail words carry the norm output and the count.
    fn mlp_gr_words(&self, p: &ForwardPrefix<'_, '_>, bo: u64) -> Result<Box<[u64; 114]>> {
        let wa = |i: usize| self.gr_weight(i);
        let s = p.scalar;
        let shape = self.shape();
        let xn = s.address(7, s.max_t * 4 * shape.hc_width())?;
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
        a[10] = s.address(8, s.max_t * 4 * shape.hc_lr)?;
        a[11] = s.address(9, s.max_t * 4 * shape.hc)?;
        a[12] = self.inner.address(20)?;
        a[13] = p.mixed;
        words[112] = xn;
        words[113] = 1;
        Ok(words)
    }
    pub(in super::super) fn mlp_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        bo: u64,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let s = p.scalar;
        let args = self.mlp_gr_words(p, bo)?;
        // Actual same GR module as prefix, stable by-value arguments. ForwardProgram
        // carries this separate scalar-module command (no reloaded module/math).
        let make = || F::GrMulti(args.clone());
        let is_plain = policy.gr == OriginalMtpGrVariant::Plain;
        let first_shape = LaunchShape::new([1, if is_plain { 1 } else { self.shape().hc as u32 }, 1], [256, 1, 1], 0);
        push(v, 17, if is_plain { 0 } else { 1 }, first_shape, vec![make()])?;
        let bytes = self.mlp_gr_shared_bytes(policy.gr, (s.plain_tile, s.shared_limit))?;
        let x = self.extents();
        let entry = second_mlp_entry(policy.gr, (s.plain_tile, self.shape().n / 2));
        let down = LaunchShape::new([x.mlp_gr_down_blocks as u32, 1, 1], [256, 1, 1], bytes as u32);
        push(v, 17, entry, down, vec![make()])?;
        push(v, 17, 3, LaunchShape::new([x.mlp_gr_up_blocks as u32, 1, 1], [256, 1, 1], 0), vec![make()])
    }
    /// Dynamic shared bytes of the second MLP GR kernel, which must fit the device limit.
    fn mlp_gr_shared_bytes(&self, gr: OriginalMtpGrVariant, (plain_tile, limit): (usize, usize)) -> Result<usize> {
        let bytes =
            if gr == OriginalMtpGrVariant::Staged { self.extents().mlp_gr_staged_shared_bytes } else { plain_tile * 4 };
        if limit < bytes {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(bytes)
    }
}
/// The second fused MLP GR entry: the staged tile, else the half- or whole-width plain tile.
fn second_mlp_entry(gr: OriginalMtpGrVariant, (plain_tile, half): (usize, usize)) -> usize {
    if gr == OriginalMtpGrVariant::Staged {
        2
    } else if plain_tile == half {
        4
    } else {
        5
    }
}
