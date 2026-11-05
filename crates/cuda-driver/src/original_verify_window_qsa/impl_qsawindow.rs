//! Moved out of the parent module by STRA-338: impl QsaWindow.

#[allow(unused_imports)]
use super::*;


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
    pub(super) fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.arena.span(name, offset, bytes)
    }
    pub(super) fn rows(&self, q: usize, rows: Rows, batched: Option<bool>) -> Result<Span> {
        if q >= 12 || rows.begin >= rows.end || rows.end > self.g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        // the recorder passes `dec_batch && n > 1`; a batched launch of one row cannot exist
        if batched == Some(true) && rows.len() < 2 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Span { tb: rows.begin, n: rows.len() })
    }
    pub(super) fn rms(&self, data: u64, gamma: u64, rows: usize, cols: usize) -> Result<Launch> {
        Launch::new(
            &DECODE_POSTOPS,
            "qsa_decode_rms",
            [grid_u32(rows)?, 1, 1],
            [256, 1, 1],
            0,
            vec![A::P(data), A::P(gamma), A::P(data), A::I32(declared_i32(cols)?), A::F32(EPS)],
        )
    }
    pub(super) fn rope_with(&self, abi: RopeAbi, data: u64, rows: usize, width: usize, positions: u64) -> Result<Launch> {
        if positions % 4 != 0 || rows == 0 || rows > 65535 || (width != 128 && width != 256) {
            return Err(Error::InvalidQwenShape);
        }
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
            RopeAbi::Extended => {
                args.extend([A::F32(r.freq_scale), A::F32(r.corr_low), A::F32(r.corr_high), A::F32(r.ext_factor), A::F32(r.mscale)])
            }
        }
        // native_rope_apply: dim3 grid((head_dim / 2 + 127) / 128, rows), 128 threads
        Launch::new(&DECODE_POSTOPS, "qsa_decode_rope", [grid_u32((width / 2).div_ceil(128))?, grid_u32(rows)?, 1], [128, 1, 1], 0, args)
    }
    pub(super) fn rope(&self, data: u64, rows: usize, width: usize, positions: u64) -> Result<Launch> {
        self.rope_with(rope_abi()?, data, rows, width, positions)
    }
    /// `norm_rope` of verify.cpp: native RMS norm (in place) then native RoPE (in place).
    pub(super) fn norm_rope(&self, data: u64, gamma: u64, rows: usize, cols: usize, positions: u64) -> Result<[Launch; 2]> {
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
            plan_bf16_gemv(x, n_in, w.weights.index_k_proj, y, id, n_in, id, count)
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
            out.extend(self.norm_rope(data, w.weights.k_norm, s.n * nkv, hd, pos)?);
        } else {
            for t in s.tb..s.tb + s.n {
                let data = self.span("kcur", t * nkv * hd * 4, nkv * hd * 4)?;
                let pos = self.span("pos", t * g.heads * 4, nkv * 4)?;
                out.extend(self.norm_rope(data, w.weights.k_norm, nkv, hd, pos)?);
            }
        }
        Ok(out)
    }

    /// `qsa_kv_append`: one `kv_append_q8_step` per row into the resident pool (if the page is resident)
    /// and the host copy.
    pub fn kv_append(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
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
            out.push(Launch::new(
                &KV_APPEND,
                "mtp_original_append",
                [grid_u32(nkv)?, grid_u32(hd / 64)?, 2],
                [64, 1, 1],
                0,
                vec![
                    A::P(kv.resident[0]),
                    A::P(kv.resident[1]),
                    A::P(kv.resident[2]),
                    A::P(kv.resident[3]),
                    A::P(kv.table),
                    A::P(step),
                    A::P(k),
                    A::P(v),
                    A::I32(declared_i32(nkv)?),
                    A::I32(declared_i32(hd)?),
                    A::I32(PAGE_SIZE),
                    A::P(kv.host[0]),
                    A::P(kv.host[1]),
                    A::P(kv.host[2]),
                    A::P(kv.host[3]),
                ],
            )?);
        }
        Ok(out)
    }

    /// `qsa_q_path`: q/gate split, q RMS norm with `attn_q_norm.weight`, RoPE with the query positions.
    pub fn q_path(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (nh, hd) = (g.heads, g.head_dim);
        let split = |from: usize, count: usize| -> Result<Launch> {
            let qfull = self.span("qfull", from * nh * 2 * hd * 4, count * nh * 2 * hd * 4)?;
            let qcur = self.span("qcur", from * nh * hd * 4, count * nh * hd * 4)?;
            // `cudaMemcpy2DAsync(qcur, HD*4, qfull, HD*2*4, HD*4, count*NH)` as the sealed word copy
            Launch::new(&SPLIT, "qsa_split_q", [grid_u32(count * nh)?, 1, 1], [256, 1, 1], 0, vec![A::P(qfull), A::P(qcur), A::I64(count as i64)])
        };
        let mut out = Vec::new();
        if batched {
            out.push(split(s.tb, s.n)?);
            let data = self.span("qcur", s.tb * nh * hd * 4, s.n * nh * hd * 4)?;
            let pos = self.span("pos", s.tb * nh * 4, s.n * nh * 4)?;
            out.extend(self.norm_rope(data, w.weights.q_norm, s.n * nh, hd, pos)?);
        } else {
            for t in s.tb..s.tb + s.n {
                out.push(split(t, 1)?);
                let data = self.span("qcur", t * nh * hd * 4, nh * hd * 4)?;
                let pos = self.span("pos", t * nh * 4, nh * 4)?;
                out.extend(self.norm_rope(data, w.weights.q_norm, nh, hd, pos)?);
            }
        }
        Ok(out)
    }

    /// `qsa_index_q_path`: indexer query projection, RMS norm with `indexer.q_norm.weight`, RoPE.
    pub fn index_q_path(&self, q: usize, w: &QsaLayerAddrs, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (n_in, iq, id, nh) = (g.n, g.index_heads, g.index_dim, g.heads);
        let gemv = |from: usize, count: usize| -> Result<Launch> {
            let x = self.span("mixed", from * n_in * 4, count * n_in * 4)?;
            let y = self.span("qidx", from * iq * id * 4, count * iq * id * 4)?;
            plan_bf16_gemv(x, n_in, w.weights.index_q_proj, y, iq * id, n_in, iq * id, count)
        };
        let mut out = Vec::new();
        if batched {
            out.push(gemv(s.tb, s.n)?);
            let data = self.span("qidx", s.tb * iq * id * 4, s.n * iq * id * 4)?;
            // pos_i = pos_ + MT * (NH + NKV); rows [t][IQ]
            let pos = self.span("pos", (g.max_t * (nh + g.kv_heads) + s.tb * iq) * 4, s.n * iq * 4)?;
            out.extend(self.norm_rope(data, w.weights.index_q_norm, s.n * iq, id, pos)?);
        } else {
            for t in s.tb..s.tb + s.n {
                out.push(gemv(t, 1)?);
                let data = self.span("qidx", t * iq * id * 4, iq * id * 4)?;
                let pos = self.span("pos", t * nh * 4, iq * 4)?;
                out.extend(self.norm_rope(data, w.weights.index_q_norm, iq, id, pos)?);
            }
        }
        Ok(out)
    }

    /// `qsa_block_scores_topk`: `qsa_block_scores` then `qsa_block_topk` over the window group's queries.
    pub fn block_scores_topk(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        w.kv.validate(g)?;
        let (mb, cap) = (max_blocks(g), g.selection);
        let qidx = self.span("qidx", s.tb * g.index_heads * g.index_dim * 4, s.n * g.index_heads * g.index_dim * 4)?;
        let steps = self.span("step", s.tb * 16, s.n * 16)?;
        let scores = self.span("scores", s.tb * mb * 4, s.n * mb * 4)?;
        let sel = self.span("sel", s.tb * cap * 4, s.n * cap * 4)?;
        let scored = if self.policy.scores_multi && s.n <= SCORE_MAX_QUERIES {
            // block_scores_multi_kernel<<<256, SCORE_WARPS * 32>>>
            Launch::new(
                &SELECT,
                "qsa_decode_scores",
                [256, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(w.kv.pooled), A::P(w.kv.dead), A::P(qidx), A::P(steps), A::I32(s.n as i32), A::I64(mb as i64), A::P(scores)],
            )?
        } else {
            // block_scores_kernel<<<(ceil(max_blocks / 8), nq), 256>>>
            Launch::new(
                &SELECT,
                SCORE_SINGLE,
                [grid_u32(mb.div_ceil(8))?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![A::P(w.kv.pooled), A::P(w.kv.dead), A::P(qidx), A::P(steps), A::I64(mb as i64), A::P(scores)],
            )?
        };
        // Original dispatches the register-resident top-k (`block_topk_reg_kernel`) while max_blocks <=
        // 1024 * 33; Original documents it as selecting the identical ids (same radix rule, ties to the
        // lowest index), and only `block_topk_kernel` is sealed, so that one is always launched.
        let topk = if self.policy.cluster_topk && s.n <= CLUSTER_MAX_QUERIES {
            // block_topk_cluster_kernel<<<(8, nq), 1024, ceil(max_blocks / 8) * 4>>> as a cluster of 8 CTAs: the same ids
            Launch::new(
                &CLUSTER,
                CLUSTER_ENTRIES[0],
                [crate::qsa_cluster::CLUSTER_CTAS, grid_u32(s.n)?, 1],
                [crate::qsa_cluster::BLOCK, 1, 1],
                crate::qsa_cluster::dynamic_smem(mb),
                vec![A::P(scores), A::P(steps), A::I64(mb as i64), A::I64(cap as i64), A::P(sel)],
            )?
            .clustered(crate::qsa_cluster::CLUSTER_CTAS)
        } else {
            Launch::new(
                &SELECT,
                "qsa_topk_ref",
                [grid_u32(s.n)?, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(scores), A::P(steps), A::I64(mb as i64), A::I64(cap as i64), A::P(sel)],
            )?
        };
        Ok(vec![scored, topk])
    }

    /// `qsa_kv_resolve`: the selections' blocks resident, device side (`kv_stream_resolve`).
    pub fn kv_resolve(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        w.kv.validate(g)?;
        // each query selects whole 4-cell blocks plus a partial one; all of them must fit the miss arrays
        if s.n * (g.selection.div_ceil(PAGE_SIZE as usize) + 1) > w.kv.slots {
            return Err(refuse!("the window's selections can miss more blocks than the resolver has slots"));
        }
        let ids = self.span("sel", s.tb * g.selection * 4, s.n * g.selection * 4)?;
        let steps = self.span("step", s.tb * 16, s.n * 16)?;
        let r = &w.kv.resolver;
        let mut resolve: Vec<A> = r.iter().map(|&a| A::P(a)).collect();
        resolve.extend([A::P(ids), A::P(steps), A::I32(s.n as i32), A::I64(w.kv.slots as i64)]);
        let mut copy = vec![A::P(r[4]), A::P(r[5]), A::P(r[6])];
        copy.extend(w.kv.host.iter().chain(&w.kv.resident).map(|&a| A::P(a)));
        Ok(vec![
            Launch::new(&RESOLVER, "leleka_qsa_resolve", [1, 1, 1], [1024, 1, 1], 0, resolve)?,
            Launch::new(&RESOLVER, "leleka_qsa_miss_copy", [96, 1, 1], [128, 1, 1], 0, copy)?,
        ])
    }

    /// `qsa_decode_attention`: `qsa_decode_attn_batch` (chunk grid `[chunks, n_head_kv, n]`, merge grid `[n_head, n]`).
    pub fn decode_attention(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        let g = &self.g;
        w.kv.validate(g)?;
        let (nh, nkv, hd, cap) = (g.heads, g.kv_heads, g.head_dim, g.selection);
        let chunks = cap.div_ceil(ATTN_CHUNK);
        let stride = scratch_floats(g);
        let qcur = self.span("qcur", s.tb * nh * hd * 4, s.n * nh * hd * 4)?;
        let ids = self.span("sel", s.tb * cap * 4, s.n * cap * 4)?;
        let steps = self.span("step", s.tb * 16, s.n * 16)?;
        let acc = self.span("attn_scratch", s.tb * stride * 4, s.n * stride * 4)?;
        let part_m = acc + (chunks * nh * hd * 4) as u64;
        let part_l = part_m + (chunks * nh * 4) as u64;
        let attn = self.span("attn", s.tb * nh * hd * 4, s.n * nh * hd * 4)?;
        // 1.0f / sqrtf(256.0f)
        let scale = 1.0f32 / (hd as f32).sqrt();
        let r = &w.kv.resident;
        let (chunk_asset, chunk_entry) = if self.policy.attn_daily {
            (&super::super::sm120::ATTN_DAILY, super::super::sm120::E_ATTN_CHUNK_DAILY)
        } else if super::super::chain::flags().qsa {
            (&super::super::chain::CHAIN, super::super::chain::E_QSA_CHUNK)
        } else {
            (&ATTENTION, "leleka_qsa_decode_chunk")
        };
        let chunk = Launch::new(
            chunk_asset,
            chunk_entry,
            [grid_u32(chunks)?, grid_u32(nkv)?, grid_u32(s.n)?],
            [256, 1, 1],
            0,
            vec![
                A::P(qcur),
                A::P(r[0]),
                A::P(r[1]),
                A::P(r[2]),
                A::P(r[3]),
                A::P(w.kv.table),
                A::P(ids),
                A::P(steps),
                A::I32(declared_i32(nkv)?),
                A::I32(PAGE_SIZE),
                A::F32(scale),
                A::P(acc),
                A::P(part_m),
                A::P(part_l),
                A::I32(declared_i32(chunks)?),
                A::I32(declared_i32(cap)?),
                A::I64(stride as i64),
            ],
        )?;
        let merge = if self.policy.attn_daily {
            Launch::new(
                &super::super::sm120::ATTN_DAILY,
                super::super::sm120::E_ATTN_MERGE_V2,
                [grid_u32(nh)?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![A::P(acc), A::P(part_m), A::P(part_l), A::I32(declared_i32(chunks)?), A::P(steps), A::P(attn), A::I64(stride as i64)],
            )?
        } else {
            Launch::new(
                &ATTENTION,
                "leleka_qsa_decode_merge",
                [grid_u32(nh)?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![A::P(acc), A::P(part_m), A::P(part_l), A::I32(declared_i32(chunks)?), A::P(attn), A::I64(stride as i64)],
            )?
        };
        Ok(vec![chunk, merge])
    }

    /// `qsa_gate`: `native_qsa_gate_apply(attn, qfull, attn32, heads, HD)`; batched = one launch over `n * NH` heads.
    pub fn gate(&self, q: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, Some(batched))?;
        let g = &self.g;
        let (nh, hd) = (g.heads, g.head_dim);
        let one = |from: usize, count: usize| -> Result<Launch> {
            let heads = count * nh;
            let attn = self.span("attn", from * nh * hd * 4, count * nh * hd * 4)?;
            let qfull = self.span("qfull", from * nh * 2 * hd * 4, count * nh * 2 * hd * 4)?;
            let out = self.span("attn32", from * nh * hd * 4, count * nh * hd * 4)?;
            Launch::new(
                &GATE,
                "verify_window_qsa_gate",
                [grid_u32((heads * hd).div_ceil(256))?, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(attn), A::P(qfull), A::P(out), A::I32(declared_i32(heads)?), A::I32(declared_i32(hd)?)],
            )
        };
        if batched {
            return Ok(vec![one(s.tb, s.n)?]);
        }
        (s.tb..s.tb + s.n).map(|t| one(t, 1)).collect()
    }
}
