//! QsaWindow launch planners for block selection and attention: block scores and top-k, KV streaming resolve,
//! split decode attention (chunk and merge) and the output gate.

use super::{
    A, ATTENTION, ATTN_CHUNK, CLUSTER, CLUSTER_ENTRIES, CLUSTER_MAX_QUERIES, Error, GATE, Launch, LaunchExtent,
    PAGE_SIZE, QsaLayerAddrs, QsaWindow, RESOLVER, Result, Rows, SCORE_MAX_QUERIES, SCORE_SINGLE, SELECT, Span,
    declared_i32, grid_u32, max_blocks, scratch_floats,
};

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
        let scored = self.scores_launch(w, s.n, mb, [qidx, steps, scores])?;
        // Original dispatches the register-resident top-k (`block_topk_reg_kernel`) while max_blocks <=
        // 1024 * 33; Original documents it as selecting the identical ids (same radix rule, ties to the
        // lowest index), and only `block_topk_kernel` is sealed, so that one is always launched.
        let topk = self.topk_launch(s.n, (mb, cap), [scores, steps, sel])?;
        Ok(vec![scored, topk])
    }

    /// The block scores of `n` queries: the multi-query kernel, or one block grid per query.
    fn scores_launch(&self, w: &QsaLayerAddrs, n: usize, mb: usize, [qidx, steps, scores]: [u64; 3]) -> Result<Launch> {
        if self.policy.scores_multi && n <= SCORE_MAX_QUERIES {
            // block_scores_multi_kernel<<<256, SCORE_WARPS * 32>>>
            let args = vec![
                A::P(w.kv.pooled),
                A::P(w.kv.dead),
                A::P(qidx),
                A::P(steps),
                A::I32(n as i32),
                A::I64(mb as i64),
                A::P(scores),
            ];
            return Launch::new(&SELECT, "qsa_decode_scores", LaunchExtent::new([256, 1, 1], [256, 1, 1], 0), args);
        }
        // block_scores_kernel<<<(ceil(max_blocks / 8), nq), 256>>>
        let args = vec![A::P(w.kv.pooled), A::P(w.kv.dead), A::P(qidx), A::P(steps), A::I64(mb as i64), A::P(scores)];
        Launch::new(
            &SELECT,
            SCORE_SINGLE,
            LaunchExtent::new([grid_u32(mb.div_ceil(8))?, grid_u32(n)?, 1], [256, 1, 1], 0),
            args,
        )
    }

    /// The top-k of `n` queries over the block scores: the thread-block cluster kernel, or `qsa_topk_ref`.
    fn topk_launch(&self, n: usize, (mb, cap): (usize, usize), [scores, steps, sel]: [u64; 3]) -> Result<Launch> {
        let args = vec![A::P(scores), A::P(steps), A::I64(mb as i64), A::I64(cap as i64), A::P(sel)];
        if self.policy.cluster_topk && n <= CLUSTER_MAX_QUERIES {
            // block_topk_cluster_kernel<<<(8, nq), 1024, ceil(max_blocks / 8) * 4>>> as a cluster of 8 CTAs:
            // the same ids
            let grid = [crate::qsa_cluster::CLUSTER_CTAS, grid_u32(n)?, 1];
            let (block, smem) = ([crate::qsa_cluster::BLOCK, 1, 1], crate::qsa_cluster::dynamic_smem(mb));
            let launch = Launch::new(&CLUSTER, CLUSTER_ENTRIES[0], LaunchExtent::new(grid, block, smem), args)?;
            return Ok(launch.clustered(crate::qsa_cluster::CLUSTER_CTAS));
        }
        Launch::new(&SELECT, "qsa_topk_ref", LaunchExtent::new([grid_u32(n)?, 1, 1], [256, 1, 1], 0), args)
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
            Launch::new(&RESOLVER, "leleka_qsa_resolve", LaunchExtent::new([1, 1, 1], [1024, 1, 1], 0), resolve)?,
            Launch::new(&RESOLVER, "leleka_qsa_miss_copy", LaunchExtent::new([96, 1, 1], [128, 1, 1], 0), copy)?,
        ])
    }

    /// `qsa_decode_attention`: `qsa_decode_attn_batch` (chunk grid `[chunks, n_head_kv, n]`, merge grid `[n_head, n]`).
    pub fn decode_attention(&self, q: usize, w: &QsaLayerAddrs, rows: Rows) -> Result<Vec<Launch>> {
        let s = self.rows(q, rows, None)?;
        w.kv.validate(&self.g)?;
        let a = self.attn_spans(&s)?;
        Ok(vec![self.attn_chunk_launch(w, &a)?, self.attn_merge_launch(&a)?])
    }

    /// The arena spans and sizes of one decode attention (`chunks` partial accumulators merged per head).
    fn attn_spans(&self, s: &Span) -> Result<AttnSpans> {
        let g = &self.g;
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
        let dims = AttnDims { n: s.n, nh, nkv, chunks, cap, stride };
        Ok(AttnSpans { qcur, ids, steps, acc, part_m, part_l, attn, dims, scale: 1.0f32 / (hd as f32).sqrt() })
    }

    /// The chunk kernel (`[chunks, n_head_kv, n]` grid): one partial softmax accumulator per chunk.
    fn attn_chunk_launch(&self, w: &QsaLayerAddrs, a: &AttnSpans) -> Result<Launch> {
        let d = &a.dims;
        let (chunk_asset, chunk_entry) = if self.policy.attn_daily {
            (&super::super::super::sm120::ATTN_DAILY, super::super::super::sm120::E_ATTN_CHUNK_DAILY)
        } else if super::super::super::chain::flags().qsa {
            (&super::super::super::chain::CHAIN, super::super::super::chain::E_QSA_CHUNK)
        } else {
            (&ATTENTION, "leleka_qsa_decode_chunk")
        };
        let grid = [grid_u32(d.chunks)?, grid_u32(d.nkv)?, grid_u32(d.n)?];
        let mut args = vec![A::P(a.qcur)];
        args.extend(w.kv.resident.iter().map(|&r| A::P(r)));
        args.extend([A::P(w.kv.table), A::P(a.ids), A::P(a.steps), A::I32(declared_i32(d.nkv)?), A::I32(PAGE_SIZE)]);
        args.extend([A::F32(a.scale), A::P(a.acc), A::P(a.part_m), A::P(a.part_l)]);
        args.extend([A::I32(declared_i32(d.chunks)?), A::I32(declared_i32(d.cap)?), A::I64(d.stride as i64)]);
        Launch::new(chunk_asset, chunk_entry, LaunchExtent::new(grid, [256, 1, 1], 0), args)
    }

    /// The merge kernel (`[n_head, n]` grid): the chunk accumulators combined into the attention output.
    fn attn_merge_launch(&self, a: &AttnSpans) -> Result<Launch> {
        let d = &a.dims;
        let grid = [grid_u32(d.nh)?, grid_u32(d.n)?, 1];
        let chunks = A::I32(declared_i32(d.chunks)?);
        let tail = A::I64(d.stride as i64);
        if self.policy.attn_daily {
            let (asset, entry) = (&super::super::super::sm120::ATTN_DAILY, super::super::super::sm120::E_ATTN_MERGE_V2);
            let args = vec![A::P(a.acc), A::P(a.part_m), A::P(a.part_l), chunks, A::P(a.steps), A::P(a.attn), tail];
            return Launch::new(asset, entry, LaunchExtent::new(grid, [256, 1, 1], 0), args);
        }
        let args = vec![A::P(a.acc), A::P(a.part_m), A::P(a.part_l), chunks, A::P(a.attn), tail];
        Launch::new(&ATTENTION, "leleka_qsa_decode_merge", LaunchExtent::new(grid, [256, 1, 1], 0), args)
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
                LaunchExtent::new([grid_u32((heads * hd).div_ceil(256))?, 1, 1], [256, 1, 1], 0),
                vec![A::P(attn), A::P(qfull), A::P(out), A::I32(declared_i32(heads)?), A::I32(declared_i32(hd)?)],
            )
        };
        if batched {
            return Ok(vec![one(s.tb, s.n)?]);
        }
        (s.tb..s.tb + s.n).map(|t| one(t, 1)).collect()
    }
}

/// Sizes of one decode attention: `n` queries, `nh` heads over `nkv` KV heads, `chunks` partials of `cap` selected
/// cells.
struct AttnDims {
    n: usize,
    nh: usize,
    nkv: usize,
    chunks: usize,
    cap: usize,
    stride: usize,
}

/// The arena spans one decode attention reads and writes.
struct AttnSpans {
    qcur: u64,
    ids: u64,
    steps: u64,
    acc: u64,
    part_m: u64,
    part_l: u64,
    attn: u64,
    dims: AttnDims,
    scale: f32,
}
