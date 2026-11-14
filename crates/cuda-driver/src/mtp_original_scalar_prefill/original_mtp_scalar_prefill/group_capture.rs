//! Capture of one group of `OriginalMtpScalarPrefill::record_impl` (STRA-338): the per-T forward owns fixed whole
//! scratch/status and stable arguments; its commands are recorded in the order of the former single function.

use super::{
    Arg, Cap, EmbeddingKind, Error, LaunchShape, OriginalMtpScalarPrefill, ProjectionBuffers, Result, ScalarCommand,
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
        let mapped = self.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let m = mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        for (dst, offset, count) in [(io.tok, 0, t), (io.step, max_t * 4, t * 4), (io.pos, max_t * 20, t * 24)] {
            let args = vec![Arg::U64(dst), Arg::U64(m.address(offset, count * 4)?), Arg::I32(count as i32)];
            Self::kernel(cmds, 3, 2, LaunchShape::new([1, 1, 1], [128, 1, 1], 0), args)?;
        }
        Ok(())
    }
    fn cap_embedding(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        match cap.embedding.kind {
            EmbeddingKind::Native { kind, row_bytes, .. } => Self::lookup_native(cmds, cap, kind, row_bytes),
            EmbeddingKind::Compressed { bits, bias, group, codes, scales, offsets, .. } => {
                let eh = cap.eh.qwen_address();
                let offsets = if offsets { eh + (codes + scales) as u64 } else { 0 };
                let args = vec![
                    Arg::U64(eh),
                    Arg::U64(eh + codes as u64),
                    Arg::U64(offsets),
                    Arg::U64(cap.io.tok),
                    Arg::I64(2560),
                    Arg::I32(bits),
                    Arg::I32(bias),
                    Arg::I32(group as i32),
                    Arg::U64((2560 / (8 / bits)) as u64),
                    Arg::U64((2560 / group) as u64),
                    Arg::U64(cap.io.emb),
                ];
                Self::kernel(cmds, 0, 5, LaunchShape::new([10, cap.t as u32, 1], [256, 1, 1], 0), args)
            }
        }
    }
    fn lookup_native(cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, kind: i32, row_bytes: usize) -> Result<()> {
        let eh = cap.eh.qwen_address();
        let args = vec![
            Arg::I32(kind),
            Arg::U64(eh),
            Arg::U64(row_bytes as u64),
            Arg::U64(cap.io.tok),
            Arg::I64(2560),
            Arg::U64(cap.io.emb),
        ];
        Self::kernel(cmds, 1, 0, LaunchShape::new([10, cap.t as u32, 1], [32, 1, 1], 0), args)
    }
    /// The embedding half: finite guard, RMS norm and the Q8 projection into `e2`; returns the Q8 scratch.
    fn cap_embed_chain(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<u64> {
        let (io, wh, t) = (&cap.io, cap.wh, cap.t);
        self.finite(cmds, io.emb, t * 2560, 0)?;
        let norm =
            vec![Arg::U64(io.emb), Arg::U64(wh[0].qwen_address()), Arg::U64(io.en), Arg::I32(2560), Arg::F32(1e-6)];
        Self::kernel(cmds, 3, 0, LaunchShape::new([t as u32, 1, 1], [1024, 1, 1], 0), norm)?;
        self.finite(cmds, io.en, t * 2560, 1)?;
        let q = self.address(15, 8 * 80 * 36)?;
        Self::quant(cmds, io.en, q, t)?;
        self.q8_guard(cmds, q, t, 2)?;
        Self::project(cmds, ProjectionBuffers { weight: wh[1].qwen_address(), quantised: q, output: io.e2 }, t, 2560)?;
        self.finite(cmds, io.e2, t * 2560, 2)?;
        Ok(q)
    }
    /// The hidden half: RMS norm of the residual and the Q8 projection into `h2`, eight columns at a time.
    fn cap_hidden(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, q: u64) -> Result<()> {
        let (io, wh, t) = (&cap.io, cap.wh, cap.t);
        let norm =
            vec![Arg::U64(io.rin), Arg::U64(wh[2].qwen_address()), Arg::U64(io.hn), Arg::I32(10240), Arg::F32(1e-6)];
        Self::kernel(cmds, 3, 0, LaunchShape::new([t as u32, 1, 1], [1024, 1, 1], 0), norm)?;
        self.finite(cmds, io.hn, t * 10240, 3)?;
        for hc in (0..t * 4).step_by(8) {
            let cols = 8.min(t * 4 - hc);
            Self::quant(cmds, io.hn + (hc * 10240) as u64, q, cols)?;
            self.q8_guard(cmds, q, cols, 4)?;
            Self::project(
                cmds,
                ProjectionBuffers { weight: wh[3].qwen_address(), quantised: q, output: io.h2 + (hc * 10240) as u64 },
                cols,
                2560,
            )?;
        }
        self.finite(cmds, io.h2, t * 10240, 4)
    }
    fn cap_gr(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        let (io, t) = (&cap.io, cap.t);
        let args = vec![Arg::U64(io.h2), Arg::U64(io.e2), Arg::U64(io.r), Arg::I64(2560), Arg::I32(4)];
        Self::kernel(cmds, 0, 4, LaunchShape::new([40, t as u32, 1], [256, 1, 1], 0), args)?;
        self.finite(cmds, io.r, t * 10240, 5)?;
        self.gr(cmds, t, cap.wh, cap.policy)?;
        self.cap_gr_guards(cmds, cap)
    }
    fn cap_gr_guards(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>) -> Result<()> {
        let t = cap.t;
        self.finite(cmds, self.address(9, t * 16)?, t * 4, 6)?;
        self.finite(cmds, self.address(7, t * 40960)?, t * 10240, 6)?;
        self.finite(cmds, self.address(8, t * 1280)?, t * 320, 7)?;
        self.finite(cmds, self.address(10, t * 16)?, t * 4, 7)?;
        self.finite(cmds, cap.io.mixed, t * 2560, 8)
    }
    /// The K and V projections of the mixed state into the current KV; returns their addresses.
    fn cap_kv(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, q: u64) -> Result<(u64, u64)> {
        let (io, wh, t) = (&cap.io, cap.wh, cap.t);
        Self::quant(cmds, io.mixed, q, t)?;
        self.q8_guard(cmds, q, t, 9)?;
        let (kc, vc) = self.current_kv(cap.ring)?;
        Self::project(cmds, ProjectionBuffers { weight: wh[7].qwen_address(), quantised: q, output: kc }, t, 512)?;
        self.finite(cmds, kc, t * 512, 10)?;
        Self::project(cmds, ProjectionBuffers { weight: wh[8].qwen_address(), quantised: q, output: vc }, t, 512)?;
        self.finite(cmds, vc, t * 512, 11)?;
        Ok((kc, vc))
    }
    /// K norm and rope, then the step append kernel for one row.
    fn cap_row(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, row: usize, kv: (u64, u64)) -> Result<()> {
        let (kc, vc) = kv;
        let k = kc + (row * 2048) as u64;
        let norm = vec![Arg::U64(k), Arg::U64(cap.wh[9].qwen_address()), Arg::U64(k), Arg::I32(256), Arg::F32(1e-6)];
        Self::kernel(cmds, 2, 9, LaunchShape::new([2, 1, 1], [256, 1, 1], 0), norm)?;
        self.finite(cmds, k, 512, 12)?;
        Self::cap_rope(cmds, cap, row, k)?;
        self.finite(cmds, k, 512, 13)?;
        self.cap_append(cmds, cap, row, (k, vc))
    }
    fn cap_rope(cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, row: usize, k: u64) -> Result<()> {
        let kv = &cap.policy.kv;
        let args = vec![
            Arg::U64(k),
            Arg::U64(k),
            Arg::I32(2),
            Arg::I32(256),
            Arg::I32(64),
            Arg::F32(kv.theta_scale),
            Arg::F32(kv.freq_scale),
            Arg::F32(kv.corr_low),
            Arg::F32(kv.corr_high),
            Arg::F32(kv.ext_factor),
            Arg::F32(kv.mscale),
            Arg::U64(cap.io.pos + (row * 96) as u64),
            Arg::U64(0),
            Arg::Words3([0; 3]),
        ];
        Self::kernel(cmds, 3, 1, LaunchShape::new([4, 2, 1], [32, 1, 1], 0), args)
    }
    /// Literal step append kernel and actual private step record, not batched prompt arithmetic.
    fn cap_append(&self, cmds: &mut Vec<ScalarCommand>, cap: &Cap<'_, 'ctx>, row: usize, kv: (u64, u64)) -> Result<()> {
        let (k, vc) = kv;
        let ring = cap.ring;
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
            Arg::U64(vc + (row * 2048) as u64),
            Arg::I32(2),
            Arg::I32(256),
            Arg::I32(4),
            Arg::U64(host[2]),
            Arg::U64(host[3]),
            Arg::U64(host[4]),
            Arg::U64(host[5]),
        ];
        Self::kernel(cmds, 5, 0, LaunchShape::new([2, 4, 2], [64, 1, 1], 0), args)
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
