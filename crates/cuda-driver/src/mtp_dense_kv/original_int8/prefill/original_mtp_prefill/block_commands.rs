//! Commands of one block of `OriginalMtpPrefill::record` (STRA-338): the embedding, hidden, GR and K/V phases are
//! recorded in the order of the former single function, then run; the append kernels follow in `append_block`.

use super::{
    A, AppendBlock, Block, BufferHandle, Call, Cmd, DraftKvPolicy, EmbeddingKind, Error, GrBufs, HOST_OFFSETS,
    HOST_RUNS, KernelAt, KernelShape, MtpOriginalInt8, NativeBatchWorkspace, OriginalMtpEmbedding, OriginalMtpPrefill,
    OriginalPromptRows, ProjectionAddresses, ProjectionDims, Result, zero_bytes,
};

impl<'ctx> OriginalMtpPrefill<'ctx> {
    /// `Self::kernel` for this program: no dynamic shared memory and `block` threads in x.
    fn kernel1(cmds: &mut Vec<Cmd>, at: KernelAt, grid: [u32; 3], block: u32, args: Vec<A>) -> Result<()> {
        Self::kernel(cmds, at, KernelShape { grid, block: [block, 1, 1], shared: 0 }, args)
    }
    fn gemm(x: BufferHandle, w: BufferHandle, y: BufferHandle, shape: [usize; 3]) -> Cmd {
        let [rows, n, k] = shape;
        Cmd::Gemm { x, w, y, rows: rows as i32, n: n as i32, k: k as i32, alpha: 1.0, beta: 0.0 }
    }
    /// Records the block, uploads its token ids and bounds, and runs it; returns the K and V addresses.
    pub(in super::super) fn compute_block(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        blk: &Block<'_>,
        operands: (&Call<'_>, &OriginalMtpEmbedding<'_, '_>),
    ) -> Result<(u64, u64)> {
        let (call, embedding) = operands;
        let mut commands = Vec::new();
        commands.try_reserve_exact(80).map_err(|_| Error::HostAllocation)?;
        let (tk, bounds) = Self::block_inputs(blk, call.tokens)?;
        let e2 = self.embed_phase(&mut commands, blk, embedding)?;
        let h2 = self.hidden_phase(&mut commands, blk)?;
        let mixed = self.gr_phase(&mut commands, blk, (h2, e2))?;
        let (kc, vc) = self.kv_phase(&mut commands, blk, mixed, call.policy)?;
        let (r, nb) = (&blk.st.r, blk.nb);
        let staging = vec![(r.handle(16, nb * 4)?, tk), (r.handle(19, 16)?, bounds)];
        self.run(rows, workspace, commands, staging)?;
        Ok((kc, vc))
    }
    fn block_inputs(blk: &Block<'_>, tokens: &[i32]) -> Result<(Vec<u8>, Vec<u8>)> {
        let nb = blk.nb;
        let mut tk = zero_bytes(nb * 4)?;
        for (dst, t) in tk.as_chunks_mut::<4>().0.iter_mut().zip(&tokens[blk.b0..blk.b0 + nb]) {
            dst.copy_from_slice(&t.to_le_bytes());
        }
        let mut bounds = zero_bytes(16)?;
        for (dst, v) in bounds.as_chunks_mut::<4>().0.iter_mut().zip([0, nb as i32, 0, (nb * 4) as i32]) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        Ok((tk, bounds))
    }
    /// Token ids, embedding rows, their RMS norm and the projection of the embedding half; returns that projection.
    fn embed_phase(
        &self,
        cmds: &mut Vec<Cmd>,
        blk: &Block<'_>,
        embedding: &OriginalMtpEmbedding<'_, '_>,
    ) -> Result<u64> {
        let (r, nb, wh, n) = (&blk.st.r, blk.nb, &blk.st.wh, self.shape.n);
        let emb = self.embed_rows(cmds, blk, embedding)?;
        let e2 = r.address(1, nb * 4 * n)?;
        let io = ProjectionAddresses { x: emb, w: wh[1].qwen_address(), y: e2 };
        self.project(cmds, r, io, ProjectionDims { rows: nb, out: n, bound_slot: 0, stage: 2 })?;
        self.finite(cmds, e2, nb * n, 2)?;
        Ok(e2)
    }
    fn embed_rows(
        &self,
        cmds: &mut Vec<Cmd>,
        blk: &Block<'_>,
        embedding: &OriginalMtpEmbedding<'_, '_>,
    ) -> Result<u64> {
        let (r, nb, wh, n) = (&blk.st.r, blk.nb, &blk.st.wh, self.shape.n);
        let iota = vec![A::U64(r.address(18, nb * 16)?), A::I32((nb * 4) as i32)];
        Self::kernel1(cmds, KernelAt::new(0, 9), [(nb * 4).div_ceil(256) as u32, 1, 1], 256, iota)?;
        let emb = r.address(0, nb * 4 * n)?;
        let tok = r.address(16, nb * 4)?;
        Self::lookup(cmds, blk, &embedding.kind, (tok, emb))?;
        self.finite(cmds, emb, nb * n, 0)?;
        let norm = vec![A::U64(emb), A::U64(wh[0].qwen_address()), A::I64(n as i64), A::I64(n as i64), A::F32(1e-6)];
        Self::kernel1(cmds, KernelAt::new(0, 0), [nb as u32, 1, 1], 256, norm)?;
        self.finite(cmds, emb, nb * n, 1)?;
        Ok(emb)
    }
    fn lookup(cmds: &mut Vec<Cmd>, blk: &Block<'_>, kind: &EmbeddingKind, io: (u64, u64)) -> Result<()> {
        let (eh, nb, n) = (blk.st.eh.qwen_address(), blk.nb, blk.st.shape.n);
        match *kind {
            EmbeddingKind::Native { kind, row_bytes, .. } => {
                Self::lookup_native(cmds, (nb, n), (kind, row_bytes), (eh, io))
            }
            EmbeddingKind::Compressed { bits, bias, group, codes, scales, offsets, .. } => {
                let (tok, emb) = io;
                let offsets = if offsets { eh + (codes + scales) as u64 } else { 0 };
                let args = vec![
                    A::U64(eh),
                    A::U64(eh + codes as u64),
                    A::U64(offsets),
                    A::U64(tok),
                    A::I64(n as i64),
                    A::I32(bits),
                    A::I32(bias),
                    A::I32(group as i32),
                    A::U64((n / (8 / bits as usize)) as u64),
                    A::U64((n / group) as u64),
                    A::U64(emb),
                ];
                Self::kernel1(cmds, KernelAt::new(0, 5), [(n / 256) as u32, nb as u32, 1], 256, args)
            }
        }
    }
    /// The native-format lookup of `nb` rows of `n` values.
    fn lookup_native(
        cmds: &mut Vec<Cmd>,
        rows: (usize, usize),
        format: (i32, usize),
        at: (u64, (u64, u64)),
    ) -> Result<()> {
        let ((nb, n), (kind, row_bytes), (eh, (tok, emb))) = (rows, format, at);
        let args = vec![A::I32(kind), A::U64(eh), A::U64(row_bytes as u64), A::U64(tok), A::I64(n as i64), A::U64(emb)];
        Self::kernel1(cmds, KernelAt::new(1, 0), [(n / 256) as u32, nb as u32, 1], 32, args)
    }
    /// The hidden state of the main model: copied from the residual, normed and projected; returns the projection.
    fn hidden_phase(&self, cmds: &mut Vec<Cmd>, blk: &Block<'_>) -> Result<u64> {
        let (st, r, nb) = (blk.st, &blk.st.r, blk.nb);
        let (n, hw) = (self.shape.n, self.shape.hc_width());
        let hn = r.address(3, nb * 4 * hw)?;
        let h2 = r.address(4, nb * 4 * hw)?;
        let src = st.rh.checked_subspan(st.rbytes, blk.b0 * 4 * hw, nb * 4 * hw)?.qwen_address();
        cmds.push(Cmd::Copy { dst: hn, src, bytes: nb * 4 * hw });
        let norm =
            vec![A::U64(hn), A::U64(st.wh[2].qwen_address()), A::I64(hw as i64), A::I64(hw as i64), A::F32(1e-6)];
        Self::kernel1(cmds, KernelAt::new(0, 0), [nb as u32, 1, 1], 256, norm)?;
        self.finite(cmds, hn, nb * hw, 3)?;
        let io = ProjectionAddresses { x: hn, w: st.wh[3].qwen_address(), y: h2 };
        self.project(cmds, r, io, ProjectionDims { rows: nb * 4, out: n, bound_slot: 1, stage: 4 })?;
        self.finite(cmds, h2, nb * hw, 4)?;
        Ok(h2)
    }
    /// The GR branch over the mixed state; returns the address of its mixed output.
    fn gr_phase(&self, cmds: &mut Vec<Cmd>, blk: &Block<'_>, hidden: (u64, u64)) -> Result<u64> {
        let g = GrBufs::new(&blk.st.r, blk.nb, &self.shape)?;
        self.gr_norm(cmds, blk, &g, hidden)?;
        self.gr_down(cmds, blk, &g)?;
        self.gr_up(cmds, blk, &g)?;
        Ok(g.mixed)
    }
    fn gr_norm(&self, cmds: &mut Vec<Cmd>, blk: &Block<'_>, g: &GrBufs, hidden: (u64, u64)) -> Result<()> {
        let (nb, wh4) = (blk.nb, blk.st.wh[4].qwen_address());
        let (n, hw) = (self.shape.n, self.shape.hc_width());
        let broadcast = vec![A::U64(hidden.0), A::U64(hidden.1), A::U64(g.rm), A::I64(n as i64), A::I32(4)];
        Self::kernel1(cmds, KernelAt::new(0, 4), [(hw / 256) as u32, nb as u32, 1], 256, broadcast)?;
        self.finite(cmds, g.rm, nb * hw, 5)?;
        let norm = vec![A::U64(g.rm), A::U64(wh4), A::F32(1e-6), A::U64(g.grs), A::U64(g.xn), A::U64(0)];
        Self::kernel1(cmds, KernelAt::new(0, 1), [(nb * 4) as u32, 1, 1], 256, norm)?;
        self.finite(cmds, g.grs, nb * 4, 6)?;
        let grid = [(nb * hw).div_ceil(256) as u32, 1, 1];
        let scan =
            vec![A::U64(g.rm), A::U64(g.grs), A::U64(wh4), A::U64(self.status(6)?.qwen_address()), A::I64(nb as i64)];
        Self::kernel1(cmds, KernelAt::new(0, 12), grid, 256, scan)?;
        let args = vec![A::U64(g.xn), A::I32((nb * hw) as i32), A::U64(self.status(6)?.qwen_address())];
        Self::kernel1(cmds, KernelAt::new(0, 14), grid, 256, args)
    }
    fn gr_down(&self, cmds: &mut Vec<Cmd>, blk: &Block<'_>, g: &GrBufs) -> Result<()> {
        let (r, nb) = (&blk.st.r, blk.nb);
        let (lr, hw) = (self.shape.hc_lr, self.shape.hc_width());
        cmds.push(Self::gemm(r.handle(8, nb * 2 * hw)?, blk.st.wh[5], r.handle(9, nb * 4 * lr)?, [nb, lr, hw]));
        self.finite(cmds, g.lo, nb * lr, 7)?;
        let grid = [(nb * lr).div_ceil(256) as u32, 1, 1];
        let round = vec![A::U64(g.lo), A::U64(g.lo16), A::U64(0), A::I64((nb * lr) as i64)];
        Self::kernel1(cmds, KernelAt::new(0, 2), grid, 256, round)?;
        let scan = vec![A::U64(g.lo), A::U64(self.status(8)?.qwen_address()), A::I64(nb as i64)];
        Self::kernel1(cmds, KernelAt::new(0, 13), grid, 256, scan)?;
        let args = vec![A::U64(g.lo16), A::I32((nb * lr) as i32), A::U64(self.status(8)?.qwen_address())];
        Self::kernel1(cmds, KernelAt::new(0, 14), grid, 256, args)
    }
    fn gr_up(&self, cmds: &mut Vec<Cmd>, blk: &Block<'_>, g: &GrBufs) -> Result<()> {
        let (r, nb, wh4) = (&blk.st.r, blk.nb, blk.st.wh[4].qwen_address());
        let (n, lr, hw) = (self.shape.n, self.shape.hc_lr, self.shape.hc_width());
        cmds.push(Self::gemm(r.handle(10, nb * 2 * lr)?, blk.st.wh[6], r.handle(6, nb * 4 * hw)?, [nb, hw, lr]));
        self.finite(cmds, g.gated, nb * hw, 9)?;
        let mix = vec![
            A::U64(g.rm),
            A::U64(g.grs),
            A::U64(wh4),
            A::U64(g.gated),
            A::U64(g.mixed),
            A::U64(0),
            A::I64(nb as i64),
            A::U64(g.mixedh),
            A::U64(0),
        ];
        Self::kernel1(cmds, KernelAt::new(0, 3), [(nb * n).div_ceil(256) as u32, 1, 1], 256, mix)?;
        let grid = [(nb * hw).div_ceil(256) as u32, 1, 1];
        let status = A::U64(self.status(10)?.qwen_address());
        let scan = vec![A::U64(g.rm), A::U64(g.grs), A::U64(wh4), A::U64(g.gated), status, A::I64(nb as i64)];
        Self::kernel1(cmds, KernelAt::new(0, 15), grid, 256, scan)?;
        self.finite(cmds, g.mixed, nb * n, 10)
    }
    /// K and V projections of the mixed state, K norm and rope; returns their addresses.
    fn kv_phase(&self, cmds: &mut Vec<Cmd>, blk: &Block<'_>, mixed: u64, policy: &DraftKvPolicy) -> Result<(u64, u64)> {
        let (r, nb, wh) = (&blk.st.r, blk.nb, &blk.st.wh);
        let kv = self.shape.kv_width();
        let kc = r.address(14, nb * 4 * kv)?;
        let vc = r.address(15, nb * 4 * kv)?;
        let io = ProjectionAddresses { x: mixed, w: wh[7].qwen_address(), y: kc };
        self.project(cmds, r, io, ProjectionDims { rows: nb, out: kv, bound_slot: 0, stage: 11 })?;
        self.finite(cmds, kc, nb * kv, 11)?;
        let io = ProjectionAddresses { x: mixed, w: wh[8].qwen_address(), y: vc };
        self.project(cmds, r, io, ProjectionDims { rows: nb, out: kv, bound_slot: 0, stage: 12 })?;
        self.finite(cmds, vc, nb * kv, 12)?;
        self.k_norm_rope(cmds, blk, kc, policy)?;
        Ok((kc, vc))
    }
    fn k_norm_rope(&self, cmds: &mut Vec<Cmd>, blk: &Block<'_>, kc: u64, policy: &DraftKvPolicy) -> Result<()> {
        let nb = blk.nb;
        let (kv_heads, head_dim, kv) = (self.shape.kv_heads, self.shape.head_dim, self.shape.kv_width());
        let key_norm = A::U64(blk.st.wh[9].qwen_address());
        let norm = vec![A::U64(kc), key_norm, A::I64(head_dim as i64), A::I64(head_dim as i64), A::F32(1e-6)];
        Self::kernel1(cmds, KernelAt::new(0, 0), [(nb * kv_heads) as u32, 1, 1], 256, norm)?;
        self.finite(cmds, kc, nb * kv, 13)?;
        let rope = vec![
            A::U64(kc),
            A::I64(kv_heads as i64),
            A::I64(head_dim as i64),
            A::I64(kv as i64),
            A::I64(blk.c0 as i64),
            A::F32(policy.theta_scale),
            A::F32(policy.freq_scale),
            A::F32(policy.corr_low),
            A::F32(policy.corr_high),
            A::F32(policy.ext_factor),
            A::F32(policy.mscale),
            A::U64(0),
            A::Words3([0; 3]),
        ];
        Self::kernel1(cmds, KernelAt::new(0, 6), [(nb * kv_heads) as u32, 1, 1], 32, rope)?;
        self.finite(cmds, kc, nb * kv, 14)
    }
    /// Appends the block's K and V to the real drafter KV ring and runs the append kernels.
    pub(in super::super) fn append_block(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        appended: AppendBlock<'_>,
    ) -> Result<()> {
        let AppendBlock { blk, kv } = appended;
        let mapped = ring.mapped()?;
        let mut host = [0u64; 8];
        for (i, n) in HOST_RUNS.into_iter().enumerate() {
            host[i + 2] = mapped.address(HOST_OFFSETS[i], n)?;
        }
        let ra = Self::ring_addresses(ring)?;
        let mut append = Vec::new();
        append.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        self.append_kernels(&mut append, blk, (kv, ra, host))?;
        self.run(rows, workspace, append, Vec::new())
    }
    fn append_kernels(
        &self,
        append: &mut Vec<Cmd>,
        blk: &Block<'_>,
        operands: ((u64, u64), [u64; 5], [u64; 8]),
    ) -> Result<()> {
        let (kv, ra, host) = operands;
        let args = Self::append_args(blk, kv, ra, host);
        Self::kernel(
            append,
            KernelAt::new(0, 7),
            KernelShape { grid: [blk.nb as u32, 2, 8], block: [64, 1, 1], shared: 0 },
            args,
        )?;
        let status = self.status(15)?.qwen_address();
        let commit = vec![
            A::U64(ra[2]),
            A::U64(ra[3]),
            A::U64(ra[4]),
            A::I64(blk.c0 as i64),
            A::I32(blk.nb as i32),
            A::U64(status),
        ];
        Self::kernel1(append, KernelAt::new(0, 10), [64, 1, 1], 256, commit)
    }
    fn ring_addresses(ring: &MtpOriginalInt8<'ctx>) -> Result<[u64; 5]> {
        Ok([ring.address(0)?, ring.address(1)?, ring.address(2)?, ring.address(3)?, ring.address(4)?])
    }
    /// Literal step append kernel and actual private step record, not batched prompt arithmetic.
    fn append_args(blk: &Block<'_>, kv: (u64, u64), ra: [u64; 5], host: [u64; 8]) -> Vec<A> {
        vec![
            A::U64(kv.0),
            A::U64(kv.1),
            A::I64(blk.c0 as i64),
            A::U64(ra[4]),
            A::I64(4),
            A::U64(0),
            A::U64(0),
            A::U64(ra[0]),
            A::U64(ra[1]),
            A::U64(ra[2]),
            A::U64(ra[3]),
            A::Words8(host),
            A::Words8([0; 8]),
        ]
    }
}
