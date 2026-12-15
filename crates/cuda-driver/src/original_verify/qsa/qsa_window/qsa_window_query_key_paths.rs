//! QsaWindow launch planners for the query, key and index paths: RMS norm and RoPE, indexer k and q projections,
//! k norm with RoPE, q/gate split, and the KV append into the resident pool and host copy.

use super::{
    A, ArenaMap, Bf16GemvExtents, DECODE_POSTOPS, EPS, Error, KV_APPEND, Launch, LaunchExtent, OriginalVerifyGeometry,
    OriginalVerifyQsaKvBinding, OriginalVerifyQsaPolicy, PAGE_SIZE, QsaLayerAddrs, QsaRope, QsaWindow, Result, RopeAbi,
    RopeRows, Rows, SPLIT, Span, StridedRows, declared_i32, grid_u32, plan_bf16_gemv, rope_abi,
};

impl<'a> QsaWindow<'a> {
    pub fn new(
        arena: &'a dyn ArenaMap,
        geometry: OriginalVerifyGeometry,
        policy: OriginalVerifyQsaPolicy,
        rope: QsaRope,
    ) -> Result<Self> {
        policy.validate()?;
        geometry.validate()?;
        if geometry.index_block != PAGE_SIZE as usize || geometry.selection != 2051 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { arena, g: geometry, policy, rope })
    }
    pub(in super::super) fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.arena.span(name, offset, bytes)
    }
    pub(in super::super) fn rows(&self, q: usize, rows: Rows, batched: Option<bool>) -> Result<Span> {
        if q >= 12 || rows.begin >= rows.end || rows.end > self.g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        // the recorder passes `dec_batch && n > 1`; a batched launch of one row cannot exist
        if batched == Some(true) && rows.len() < 2 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Span { tb: rows.begin, n: rows.len() })
    }
    pub(in super::super) fn rms(&self, data: u64, gamma: u64, rows: usize, cols: usize) -> Result<Launch> {
        Launch::new(
            &DECODE_POSTOPS,
            "qsa_decode_rms",
            LaunchExtent::new([grid_u32(rows)?, 1, 1], [256, 1, 1], 0),
            vec![A::P(data), A::P(gamma), A::P(data), A::I32(declared_i32(cols)?), A::F32(EPS)],
        )
    }
    pub(in super::super) fn rope_with(&self, abi: RopeAbi, target: RopeRows, positions: u64) -> Result<Launch> {
        let RopeRows { data, rows, width } = target;
        if !positions.is_multiple_of(4) || rows == 0 || rows > 65535 || (width != 128 && width != 256) {
            return Err(Error::InvalidQwenShape);
        }
        let args = self.rope_args(abi, target, positions)?;
        // native_rope_apply: dim3 grid((head_dim / 2 + 127) / 128, rows), 128 threads
        Launch::new(
            &DECODE_POSTOPS,
            "qsa_decode_rope",
            LaunchExtent::new([grid_u32((width / 2).div_ceil(128))?, grid_u32(rows)?, 1], [128, 1, 1], 0),
            args,
        )
    }
    /// The kernel arguments of one RoPE launch; the frozen ABI refuses a scaled RoPE, the extended one appends it.
    fn rope_args(&self, abi: RopeAbi, target: RopeRows, positions: u64) -> Result<Vec<A>> {
        let RopeRows { data, rows, width } = target;
        let r = &self.rope;
        let mut args = vec![
            A::P(data),
            A::P(data),
            A::I32(declared_i32(rows)?),
            A::I32(declared_i32(width)?),
            A::F32(r.theta_scale),
            A::P(positions),
        ];
        match abi {
            RopeAbi::Frozen if !r.is_identity() => {
                return Err(refuse!("scaled RoPE needs the regenerated qsa_decode_postops.ptx (ROPE-ARGS ABI 1)"));
            }
            RopeAbi::Frozen => {}
            RopeAbi::Extended => args.extend([
                A::F32(r.freq_scale),
                A::F32(r.corr_low),
                A::F32(r.corr_high),
                A::F32(r.ext_factor),
                A::F32(r.mscale),
            ]),
        }
        Ok(args)
    }
    pub(in super::super) fn rope(&self, data: u64, rows: usize, width: usize, positions: u64) -> Result<Launch> {
        self.rope_with(rope_abi()?, RopeRows { data, rows, width }, positions)
    }
    /// `norm_rope` of verify.cpp: native RMS norm (in place) then native RoPE (in place).
    pub(in super::super) fn norm_rope(&self, target: RopeRows, gamma: u64, positions: u64) -> Result<[Launch; 2]> {
        let RopeRows { data, rows, width: cols } = target;
        Ok([self.rms(data, gamma, rows, cols)?, self.rope(data, rows, cols, positions)?])
    }

    /// `qsa_index_k`: indexer k projection, `idx_raw[q][row] = mixed[row] * indexer.k_proj`.
    pub fn index_k(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (n_in, id) = (g.n, g.index_dim);
        let gemv = |from: usize, count: usize| -> Result<Launch> {
            let x = self.span("mixed", from * n_in * 4, count * n_in * 4)?;
            let y = self.span("idx_raw_L", (q * g.max_t + from) * id * 4, count * id * 4)?;
            plan_bf16_gemv(
                StridedRows::new(x, n_in),
                w.weights.index_k_proj,
                StridedRows::new(y, id),
                Bf16GemvExtents::new(n_in, id, count),
            )
        };
        if batched {
            return Ok(vec![gemv(s.tb, s.n)?]);
        }
        (s.tb..s.tb + s.n).map(|t| gemv(t, 1)).collect()
    }

    /// `qsa_k_norm_rope`: K per-head RMS norm with `attn_k_norm.weight`, then RoPE with the K row positions.
    pub fn k_norm_rope(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (nkv, hd) = (g.kv_heads, g.head_dim);
        let mut out = Vec::new();
        if batched {
            let data = self.span("kcur", s.tb * nkv * hd * 4, s.n * nkv * hd * 4)?;
            // pos_k = pos_ + MT * NH; rows [t][NKV]
            let pos = self.span("pos", (g.max_t * g.heads + s.tb * nkv) * 4, s.n * nkv * 4)?;
            out.extend(self.norm_rope(RopeRows { data, rows: s.n * nkv, width: hd }, w.weights.k_norm, pos)?);
        } else {
            for t in s.tb..s.tb + s.n {
                let data = self.span("kcur", t * nkv * hd * 4, nkv * hd * 4)?;
                let pos = self.span("pos", t * g.heads * 4, nkv * 4)?;
                out.extend(self.norm_rope(RopeRows { data, rows: nkv, width: hd }, w.weights.k_norm, pos)?);
            }
        }
        Ok(out)
    }

    /// `qsa_kv_append`: one `kv_append_q8_step` per row into the resident pool (if the page is resident)
    /// and the host copy.
    pub fn kv_append(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        if self.policy.fused_prelude {
            return Ok(vec![self.kv_rows(q, w, rows)?]);
        }
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        let (nkv, hd) = (g.kv_heads, g.head_dim);
        let kv = &w.kv;
        kv.validate(g)?;
        let mut out = Vec::with_capacity(s.n);
        for t in s.tb..s.tb + s.n {
            let step = self.span("step", t * 16, 16)?;
            let k = self.span("kcur", t * nkv * hd * 4, nkv * hd * 4)?;
            let v = self.span("vcur", t * nkv * hd * 4, nkv * hd * 4)?;
            out.push(append_launch(kv, [step, k, v], (nkv, hd))?);
        }
        Ok(out)
    }

    /// The q/gate split of `count` rows from row `from`.
    fn split_q(&self, from: usize, count: usize) -> Result<Launch> {
        let (nh, hd) = (self.g.heads, self.g.head_dim);
        let qfull = self.span("qfull", from * nh * 2 * hd * 4, count * nh * 2 * hd * 4)?;
        let qcur = self.span("qcur", from * nh * hd * 4, count * nh * hd * 4)?;
        // `cudaMemcpy2DAsync(qcur, HD*4, qfull, HD*2*4, HD*4, count*NH)` as the sealed word copy
        let args = vec![A::P(qfull), A::P(qcur), A::I64(count as i64)];
        Launch::new(&SPLIT, "qsa_split_q", LaunchExtent::new([grid_u32(count * nh)?, 1, 1], [256, 1, 1], 0), args)
    }

    /// `qsa_q_path`: q/gate split, q RMS norm with `attn_q_norm.weight`, RoPE with the query positions.
    pub fn q_path(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let mut out = Vec::new();
        if batched {
            self.q_chunk(w, (s.tb, s.n), &mut out)?;
        } else {
            for t in s.tb..s.tb + s.n {
                self.q_chunk(w, (t, 1), &mut out)?;
            }
        }
        Ok(out)
    }

    /// The q path of `count` rows from row `from`: split, then norm + RoPE.
    fn q_chunk(&self, w: &QsaLayerAddrs, (from, count): (usize, usize), out: &mut Vec<Launch>) -> Result<()> {
        let (nh, hd) = (self.g.heads, self.g.head_dim);
        out.push(self.split_q(from, count)?);
        let data = self.span("qcur", from * nh * hd * 4, count * nh * hd * 4)?;
        let pos = self.span("pos", from * nh * 4, count * nh * 4)?;
        out.extend(self.norm_rope(RopeRows { data, rows: count * nh, width: hd }, w.weights.q_norm, pos)?);
        Ok(())
    }

    /// `qsa_index_q_path`: indexer query projection, RMS norm with `indexer.q_norm.weight`, RoPE.
    pub fn index_q_path(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (iq, nh) = (g.index_heads, g.heads);
        let mut out = Vec::new();
        if batched {
            // pos_i = pos_ + MT * (NH + NKV); rows [t][IQ]
            let pos = ((g.max_t * (nh + g.kv_heads) + s.tb * iq) * 4, s.n * iq * 4);
            self.index_q_chunk(w, (s.tb, s.n), pos, &mut out)?;
        } else {
            for t in s.tb..s.tb + s.n {
                self.index_q_chunk(w, (t, 1), (t * nh * 4, iq * 4), &mut out)?;
            }
        }
        Ok(out)
    }

    /// The indexer q path of `count` rows from row `from`: projection, then norm + RoPE with the `pos` span
    /// (`(offset, bytes)`).
    fn index_q_chunk(
        &self,
        w: &QsaLayerAddrs,
        (from, count): (usize, usize),
        pos: (usize, usize),
        out: &mut Vec<Launch>,
    ) -> Result<()> {
        let g = &self.g;
        let (n_in, iq, id) = (g.n, g.index_heads, g.index_dim);
        let x = self.span("mixed", from * n_in * 4, count * n_in * 4)?;
        let y = self.span("qidx", from * iq * id * 4, count * iq * id * 4)?;
        out.push(plan_bf16_gemv(
            StridedRows::new(x, n_in),
            w.weights.index_q_proj,
            StridedRows::new(y, iq * id),
            Bf16GemvExtents::new(n_in, iq * id, count),
        )?);
        let data = self.span("qidx", from * iq * id * 4, count * iq * id * 4)?;
        let pos = self.span("pos", pos.0, pos.1)?;
        out.extend(self.norm_rope(RopeRows { data, rows: count * iq, width: id }, w.weights.index_q_norm, pos)?);
        Ok(())
    }
}

/// One `kv_append_q8_step` into the resident pool (if the page is resident) and the host copy.
fn append_launch(kv: &OriginalVerifyQsaKvBinding, [step, k, v]: [u64; 3], (nkv, hd): (usize, usize)) -> Result<Launch> {
    let grid = [grid_u32(nkv)?, grid_u32(hd / 64)?, 2];
    let mut args: Vec<A> = kv.resident.iter().map(|&a| A::P(a)).collect();
    args.extend([A::P(kv.table), A::P(step), A::P(k), A::P(v)]);
    args.extend([A::I32(declared_i32(nkv)?), A::I32(declared_i32(hd)?), A::I32(PAGE_SIZE)]);
    args.extend(kv.host.iter().map(|&a| A::P(a)));
    Launch::new(&KV_APPEND, "mtp_original_append", LaunchExtent::new(grid, [64, 1, 1], 0), args)
}
