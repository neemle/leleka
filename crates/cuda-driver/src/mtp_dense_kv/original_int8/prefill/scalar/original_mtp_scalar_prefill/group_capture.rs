//! Capture of one group of `OriginalMtpScalarPrefill::record_impl` (STRA-338): the per-T forward owns fixed whole
//! scratch/status and stable arguments; its commands are recorded in the order of the former single function. The
//! widths come from the draft shape of the served model (STRA-409).

use super::{
    Arg, Cap, EmbeddingKind, Error, LaunchShape, OriginalMtpScalarPrefill, ProjectionBuffers, Result, ScalarCommand,
    physical_layout::POS_ROW_BYTES,
};

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    /// Captured per-T forward owns fixed whole scratch/status and stable arguments.
    pub(in super::super) fn capture_group(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        self.cap_inputs(cmds, cap)?;
        self.cap_embedding(cmds, cap)?;
        let q = self.cap_embed_chain(cmds, cap)?;
        self.cap_hidden(cmds, cap, q)?;
        self.cap_gr(cmds, cap)?;
        let kv = self.cap_kv(cmds, cap, q)?;
        for row in 0..cap.t {
            self.cap_row(cmds, cap, row, kv)?;
        }
        self.cap_commit(cmds, cap)
    }
    fn cap_inputs(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        Self::kernel(
            cmds,
            0,
            11,
            LaunchShape::new([1, 1, 1], [256, 1, 1], 0),
            vec![Arg::U64(self.flag(0, 0)?), Arg::I32(64)],
        )?;
        if cap.policy.per_group_sync {
            self.cap_map_inputs(cmds, cap)?;
        }
        Ok(())
    }
    fn cap_map_inputs(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        let (io, t, max_t) = (&cap.io, cap.t, self.max_t);
        let pos_words = POS_ROW_BYTES / 4;
        let mapped = self.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let m = mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        for (dst, offset, count) in [(io.tok, 0, t), (io.step, max_t * 4, t * 4), (io.pos, max_t * 20, t * pos_words)] {
            let args = vec![Arg::U64(dst), Arg::U64(m.address(offset, count * 4)?), Arg::I32(count as i32)];
            Self::kernel(cmds, 3, 2, LaunchShape::new([1, 1, 1], [128, 1, 1], 0), args)?;
        }
        Ok(())
    }
    fn cap_embedding(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        let n = self.shape.n;
        let grid = LaunchShape::new([(n / 256) as u32, cap.t as u32, 1], [256, 1, 1], 0);
        match cap.embedding.kind {
            EmbeddingKind::Native { kind, row_bytes, .. } => self.lookup_native(cmds, cap, kind, row_bytes),
            EmbeddingKind::Compressed { bits, bias, group, codes, scales, offsets, .. } => {
                let eh = cap.eh.qwen_address();
                let offsets = if offsets { eh + (codes + scales) as u64 } else { 0 };
                let args = vec![
                    Arg::U64(eh),
                    Arg::U64(eh + codes as u64),
                    Arg::U64(offsets),
                    Arg::U64(cap.io.tok),
                    Arg::I64(n as i64),
                    Arg::I32(bits),
                    Arg::I32(bias),
                    Arg::I32(group as i32),
                    Arg::U64((n / (8 / bits as usize)) as u64),
                    Arg::U64((n / group) as u64),
                    Arg::U64(cap.io.emb),
                ];
                Self::kernel(cmds, 0, 5, grid, args)
            }
        }
    }
    fn lookup_native(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        cap: &Cap<'_, 'ctx>,
        kind: i32,
        row_bytes: usize,
    ) -> Result<()> {
        let n = self.shape.n;
        let eh = cap.eh.qwen_address();
        let args = vec![
            Arg::I32(kind),
            Arg::U64(eh),
            Arg::U64(row_bytes as u64),
            Arg::U64(cap.io.tok),
            Arg::I64(n as i64),
            Arg::U64(cap.io.emb),
        ];
        Self::kernel(cmds, 1, 0, LaunchShape::new([(n / 256) as u32, cap.t as u32, 1], [32, 1, 1], 0), args)
    }
    /// The embedding half: finite guard, RMS norm and the Q8 projection into `e2`; returns the Q8 scratch.
    fn cap_embed_chain(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<u64> {
        let (io, wh, t, n) = (&cap.io, cap.wh, cap.t, self.shape.n);
        self.finite(cmds, io.emb, t * n, 0)?;
        let norm =
            vec![Arg::U64(io.emb), Arg::U64(wh[0].qwen_address()), Arg::U64(io.en), Arg::I32(n as i32), Arg::F32(1e-6)];
        Self::kernel(cmds, 3, 0, LaunchShape::new([t as u32, 1, 1], [1024, 1, 1], 0), norm)?;
        self.finite(cmds, io.en, t * n, 1)?;
        let q = self.address(15, 8 * (n / 32) * 36)?;
        Self::quant(cmds, io.en, q, (t, n))?;
        self.q8_guard(cmds, q, t, 2)?;
        let weights = ProjectionBuffers { weight: wh[1].qwen_address(), quantised: q, output: io.e2 };
        Self::project(cmds, weights, &self.shape, (t, n))?;
        self.finite(cmds, io.e2, t * n, 2)?;
        Ok(q)
    }
    /// The hidden half: RMS norm of the residual and the Q8 projection into `h2`, eight columns at a time.
    fn cap_hidden(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, q: u64) -> Result<()> {
        let (io, wh, t) = (&cap.io, cap.wh, cap.t);
        let (n, hw) = (self.shape.n, self.shape.hc_width());
        let norm = vec![
            Arg::U64(io.rin),
            Arg::U64(wh[2].qwen_address()),
            Arg::U64(io.hn),
            Arg::I32(hw as i32),
            Arg::F32(1e-6),
        ];
        Self::kernel(cmds, 3, 0, LaunchShape::new([t as u32, 1, 1], [1024, 1, 1], 0), norm)?;
        self.finite(cmds, io.hn, t * hw, 3)?;
        for hc in (0..t * self.shape.hc).step_by(8) {
            let cols = 8.min(t * self.shape.hc - hc);
            Self::quant(cmds, io.hn + (hc * n * 4) as u64, q, (cols, n))?;
            self.q8_guard(cmds, q, cols, 4)?;
            let output = io.h2 + (hc * n * 4) as u64;
            let weights = ProjectionBuffers { weight: wh[3].qwen_address(), quantised: q, output };
            Self::project(cmds, weights, &self.shape, (cols, n))?;
        }
        self.finite(cmds, io.h2, t * hw, 4)
    }
    fn cap_gr(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        let (io, t) = (&cap.io, cap.t);
        let (n, hw) = (self.shape.n, self.shape.hc_width());
        let args =
            vec![Arg::U64(io.h2), Arg::U64(io.e2), Arg::U64(io.r), Arg::I64(n as i64), Arg::I32(self.shape.hc as i32)];
        Self::kernel(cmds, 0, 4, LaunchShape::new([(hw / 256) as u32, t as u32, 1], [256, 1, 1], 0), args)?;
        self.finite(cmds, io.r, t * hw, 5)?;
        self.gr(cmds, t, cap.wh, cap.policy)?;
        self.cap_gr_guards(cmds, cap)
    }
    fn cap_gr_guards(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        let t = cap.t;
        let (n, hw, lr, hc) = (self.shape.n, self.shape.hc_width(), self.shape.hc_lr, self.shape.hc);
        self.finite(cmds, self.address(9, t * 4 * hc)?, t * hc, 6)?;
        self.finite(cmds, self.address(7, t * 4 * hw)?, t * hw, 6)?;
        self.finite(cmds, self.address(8, t * 4 * lr)?, t * lr, 7)?;
        self.finite(cmds, self.address(10, t * 4 * hc)?, t * hc, 7)?;
        self.finite(cmds, cap.io.mixed, t * n, 8)
    }
    /// The K and V projections of the mixed state into the current KV; returns their addresses.
    fn cap_kv(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, q: u64) -> Result<(u64, u64)> {
        let (io, wh, t) = (&cap.io, cap.wh, cap.t);
        let (n, kv) = (self.shape.n, self.shape.kv_width());
        Self::quant(cmds, io.mixed, q, (t, n))?;
        self.q8_guard(cmds, q, t, 9)?;
        let (kc, vc) = self.current_kv(cap.ring)?;
        let key = ProjectionBuffers { weight: wh[7].qwen_address(), quantised: q, output: kc };
        Self::project(cmds, key, &self.shape, (t, kv))?;
        self.finite(cmds, kc, t * kv, 10)?;
        let value = ProjectionBuffers { weight: wh[8].qwen_address(), quantised: q, output: vc };
        Self::project(cmds, value, &self.shape, (t, kv))?;
        self.finite(cmds, vc, t * kv, 11)?;
        Ok((kc, vc))
    }
    /// K norm and rope, then the step append kernel for one row.
    fn cap_row(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, row: usize, kv: (u64, u64)) -> Result<()> {
        let (kc, vc) = kv;
        let s = &self.shape;
        let k = kc + (row * s.kv_width() * 4) as u64;
        let norm = vec![
            Arg::U64(k),
            Arg::U64(cap.wh[9].qwen_address()),
            Arg::U64(k),
            Arg::I32(s.head_dim as i32),
            Arg::F32(1e-6),
        ];
        Self::kernel(cmds, 2, 9, LaunchShape::new([s.kv_heads as u32, 1, 1], [256, 1, 1], 0), norm)?;
        self.finite(cmds, k, s.kv_width(), 12)?;
        self.cap_rope(cmds, cap, row, k)?;
        self.finite(cmds, k, s.kv_width(), 13)?;
        self.cap_append(cmds, cap, row, (k, vc))
    }
    fn cap_rope(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, row: usize, k: u64) -> Result<()> {
        let kv = &cap.policy.kv;
        let s = &self.shape;
        let args = vec![
            Arg::U64(k),
            Arg::U64(k),
            Arg::I32(s.kv_heads as i32),
            Arg::I32(s.head_dim as i32),
            Arg::I32(64),
            Arg::F32(kv.theta_scale),
            Arg::F32(kv.freq_scale),
            Arg::F32(kv.corr_low),
            Arg::F32(kv.corr_high),
            Arg::F32(kv.ext_factor),
            Arg::F32(kv.mscale),
            Arg::U64(cap.io.pos + (row * POS_ROW_BYTES) as u64),
            Arg::U64(0),
            Arg::Words3([0; 3]),
        ];
        Self::kernel(cmds, 3, 1, LaunchShape::new([4, s.kv_heads as u32, 1], [32, 1, 1], 0), args)
    }
    /// Literal step append kernel and actual private step record, not batched prompt arithmetic.
    fn cap_append(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, row: usize, kv: (u64, u64)) -> Result<()> {
        let (k, vc) = kv;
        let ring = cap.ring;
        let s = &self.shape;
        let mut host = [0u64; 8];
        host[2..6].copy_from_slice(&ring.host_addresses()?);
        let args = vec![
            Arg::U64(ring.address(0)?),
            Arg::U64(ring.address(1)?),
            Arg::U64(ring.address(2)?),
            Arg::U64(ring.address(3)?),
            Arg::U64(ring.address(4)?),
            Arg::U64(cap.io.step + (row * 16) as u64),
            Arg::U64(k),
            Arg::U64(vc + (row * s.kv_width() * 4) as u64),
            Arg::I32(s.kv_heads as i32),
            Arg::I32(s.head_dim as i32),
            Arg::I32(4),
            Arg::U64(host[2]),
            Arg::U64(host[3]),
            Arg::U64(host[4]),
            Arg::U64(host[5]),
        ];
        Self::kernel(cmds, 5, 0, LaunchShape::new([s.kv_heads as u32, 4, 2], [64, 1, 1], 0), args)
    }
    fn cap_commit(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        let ring = cap.ring;
        let args = vec![
            Arg::U64(ring.address(2)?),
            Arg::U64(ring.address(3)?),
            Arg::U64(ring.address(4)?),
            Arg::U64(cap.io.step),
            Arg::I32(cap.t as i32),
            Arg::U64(self.flag(0, 14)?),
        ];
        Self::kernel(cmds, 3, 3, LaunchShape::new([64, 1, 1], [256, 1, 1], 0), args)
    }
}
