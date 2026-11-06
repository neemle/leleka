//! Moved out of the parent module by STRA-338: impl QsaWindow (2).

#[allow(unused_imports)]
use super::*;

impl<'a> QsaWindow<'a> {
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
                vec![
                    A::P(w.kv.pooled),
                    A::P(w.kv.dead),
                    A::P(qidx),
                    A::P(steps),
                    A::I32(s.n as i32),
                    A::I64(mb as i64),
                    A::P(scores),
                ],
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
            (&super::super::super::sm120::ATTN_DAILY, super::super::super::sm120::E_ATTN_CHUNK_DAILY)
        } else if super::super::super::chain::flags().qsa {
            (&super::super::super::chain::CHAIN, super::super::super::chain::E_QSA_CHUNK)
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
                &super::super::super::sm120::ATTN_DAILY,
                super::super::super::sm120::E_ATTN_MERGE_V2,
                [grid_u32(nh)?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![
                    A::P(acc),
                    A::P(part_m),
                    A::P(part_l),
                    A::I32(declared_i32(chunks)?),
                    A::P(steps),
                    A::P(attn),
                    A::I64(stride as i64),
                ],
            )?
        } else {
            Launch::new(
                &ATTENTION,
                "leleka_qsa_decode_merge",
                [grid_u32(nh)?, grid_u32(s.n)?, 1],
                [256, 1, 1],
                0,
                vec![
                    A::P(acc),
                    A::P(part_m),
                    A::P(part_l),
                    A::I32(declared_i32(chunks)?),
                    A::P(attn),
                    A::I64(stride as i64),
                ],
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
