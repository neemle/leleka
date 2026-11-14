//! The attention half of a layer: Q, K and V, the half precision cache, the attention region and the output
//! projection.

use super::forward_pass::Pass;
use super::{
    Arc, AttentionParts, Bias, ChunkCounter, Dispatch, Layer, MatvecJob, Model, ModelError, QMatrix, RwLock, State, ops,
};

/// The products of Wq, Wk and Wv for the batch, `[row][token]` each.
type Qkv = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Everything the attention region needs, owned so the pool can run it on every participant.
struct AttentionRegion {
    qs: Arc<Vec<f32>>,
    kc: Arc<RwLock<Vec<u16>>>,
    vc: Arc<RwLock<Vec<u16>>>,
    sinks: Arc<Vec<f32>>,
    counter: Arc<ChunkCounter>,
    n_head_kv: usize,
    window: usize,
    sliding: bool,
    pos0: usize,
    group: usize,
    head_dim: usize,
    kv_width: usize,
    q_width: usize,
    dispatch: Dispatch,
}

impl AttentionRegion {
    /// One participant: claim (token, KV head) items until none is left.
    fn run(&self) -> AttentionParts {
        let kc = self.kc.read().expect("KV cache lock");
        let vc = self.vc.read().expect("KV cache lock");
        let mut done = Vec::new();
        let mut scores = Vec::new();
        while let Some(item) = self.counter.claim() {
            done.push(self.attend_item(item, &kc, &vc, &mut scores)?);
        }
        Ok(done)
    }

    /// The query heads of one KV head for one token, attended together.
    fn attend_item(
        &self,
        item: usize,
        kc: &[u16],
        vc: &[u16],
        scores: &mut Vec<f32>,
    ) -> Result<(usize, usize, Vec<f32>), ModelError> {
        let (group, hd, kw) = (self.group, self.head_dim, self.kv_width);
        let (t, kvh) = (item / self.n_head_kv, item % self.n_head_kv);
        let (first, attended) = self.attended_range(t);
        scores.resize(group * attended, 0.0f32);
        let mut out = vec![0.0f32; group * hd];
        let start = first * kw + kvh * hd;
        ops::attend_group_with_sink(
            self.query_group(t, kvh),
            ops::KvRows {
                keys: &kc[start..],
                values: &vc[start..],
                stride: kw,
                n: attended,
            },
            &self.dispatch,
            scores,
            &mut out,
        )
        .map_err(|e| ModelError::Invalid(format!("attention kernel: {e}")))?;
        Ok((t, kvh, out))
    }

    /// The first attended position and the number of attended positions of token `t`.
    fn attended_range(&self, t: usize) -> (usize, usize) {
        let pos = self.pos0 + t;
        let first = if self.sliding {
            (pos + 1).saturating_sub(self.window)
        } else {
            0
        };
        (first, pos + 1 - first)
    }

    /// The query heads of KV head `kvh` for token `t`, which are adjacent in `qs`, with their sinks.
    fn query_group(&self, t: usize, kvh: usize) -> ops::Group<'_> {
        let (group, hd) = (self.group, self.head_dim);
        let query_start = t * self.q_width + kvh * group * hd;
        ops::Group {
            queries: &self.qs[query_start..query_start + group * hd],
            sinks: &self.sinks[kvh * group..(kvh + 1) * group],
            scale: 1.0 / (hd as f32).sqrt(),
        }
    }
}

/// Column `t` of an `[row][token]` product, `len` rows long.
fn product_column(product: &[f32], n: usize, t: usize, len: usize) -> Vec<f32> {
    (0..len).map(|r| product[r * n + t]).collect()
}

/// Rotate every head of `x` with the rotation of its token.
fn rotate_heads(x: &mut [f32], head_dim: usize, rotation: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(head_dim) {
        ops::rope_neox(head, rotation);
    }
}

impl Model {
    /// Attention of layer `l` for the whole batch, added into `xs`.
    pub(super) fn attention_block(
        &self,
        state: &mut State,
        l: usize,
        xs: &mut [Vec<f32>],
        pass: &mut Pass,
    ) -> Result<(), ModelError> {
        let layer = &self.layers[l];
        // --- attention: region 1 computes Q, K and V of every token together ---
        let (q_out, k_out, v_out) = self.qkv_region(layer, xs, pass)?;
        state.profile.qkv_region += pass.lap();
        let qs = self.rotate_queries(pass, &q_out);
        self.store_rotated_kv(state, l, pass, [&k_out, &v_out])?;
        let attns = self.attention_region(state, l, pass, qs)?;
        state.profile.attention += pass.lap();
        self.add_output_projection(layer, xs, &attns)?;
        state.profile.o_region += pass.lap();
        Ok(())
    }

    /// Region 1: the normalised, quantized batch against Wq, Wk and Wv.
    fn qkv_region(
        &self,
        layer: &Layer,
        xs: &[Vec<f32>],
        pass: &mut Pass,
    ) -> Result<Qkv, ModelError> {
        let mut hqs = Vec::with_capacity(pass.n);
        for x in xs {
            ops::rms_norm(x, &layer.attn_norm, self.config.rms_eps, &mut pass.h);
            hqs.push(self.quantize(&pass.h)?);
        }
        let job = |m: &QMatrix, bias: &Arc<Vec<f32>>| MatvecJob {
            matrix: m.clone(),
            first_row: 0,
            rows: m.rows,
            acts: hqs.clone(),
            bias: Some(Bias {
                data: bias.clone(),
                offset: 0,
            }),
        };
        let mut qkv = self
            .run_region(vec![
                job(&layer.wq, &layer.bq),
                job(&layer.wk, &layer.bk),
                job(&layer.wv, &layer.bv),
            ])?
            .into_iter();
        Ok((qkv.next().unwrap(), qkv.next().unwrap(), qkv.next().unwrap()))
    }

    /// Q per token, rotated with the rotation of its token.
    fn rotate_queries(&self, pass: &Pass, q_out: &[f32]) -> Vec<f32> {
        let c = &self.config;
        let (n, hd, qw) = (pass.n, c.head_dim, c.q_width());
        let mut qs = vec![0.0f32; n * qw];
        for t in 0..n {
            let q_t = &mut qs[t * qw..(t + 1) * qw];
            for (r, slot) in q_t.iter_mut().enumerate() {
                *slot = q_out[r * n + t];
            }
            rotate_heads(q_t, hd, &pass.rotations[t]);
        }
        qs
    }

    /// Rotate K and write K and V into the half precision cache at the batch positions.
    fn store_rotated_kv(
        &self,
        state: &State,
        l: usize,
        pass: &Pass,
        [k_out, v_out]: [&[f32]; 2],
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let (n, hd, kw) = (pass.n, c.head_dim, c.kv_width());
        let mut kc = state.k[l].write().expect("KV cache lock");
        let mut vc = state.v[l].write().expect("KV cache lock");
        for t in 0..n {
            let p = pass.pos0 + t;
            let mut k_t = product_column(k_out, n, t, kw);
            let v_t = product_column(v_out, n, t, kw);
            rotate_heads(&mut k_t, hd, &pass.rotations[t]);
            // the cache holds half precision, as llama.cpp's default does
            self.store_half(&k_t, &mut kc[p * kw..(p + 1) * kw])?;
            self.store_half(&v_t, &mut vc[p * kw..(p + 1) * kw])?;
        }
        Ok(())
    }

    fn store_half(&self, src: &[f32], dst: &mut [u16]) -> Result<(), ModelError> {
        self.dispatch
            .f32_to_f16(src, dst)
            .map_err(|e| ModelError::Invalid(format!("cache conversion: {e}")))
    }

    /// The attention region of layer `l` for the batch, owning what every participant reads.
    fn attention_job(&self, state: &State, l: usize, pass: &Pass, qs: Vec<f32>) -> AttentionRegion {
        let c = &self.config;
        AttentionRegion {
            qs: Arc::new(qs),
            kc: state.k[l].clone(),
            vc: state.v[l].clone(),
            sinks: self.layers[l].sinks.clone(),
            counter: ChunkCounter::new(pass.n * c.n_head_kv),
            n_head_kv: c.n_head_kv,
            window: c.sliding_window,
            sliding: c.is_sliding(l),
            pos0: pass.pos0,
            group: c.n_head / c.n_head_kv,
            head_dim: c.head_dim,
            kv_width: c.kv_width(),
            q_width: c.q_width(),
            dispatch: self.dispatch,
        }
    }

    /// Region 2: attention, one work item per (token, KV head); the query heads that share a KV head are
    /// computed together. Returns the attention output of every token.
    fn attention_region(
        &self,
        state: &State,
        l: usize,
        pass: &Pass,
        qs: Vec<f32>,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let c = &self.config;
        let region = self.attention_job(state, l, pass, qs);
        let span = region.group * c.head_dim;
        let parts: Vec<AttentionParts> = self.pool.broadcast(move |_| region.run());
        let mut attns = vec![vec![0.0f32; c.q_width()]; pass.n];
        for part in parts {
            for (t, kvh, out) in part? {
                attns[t][kvh * span..(kvh + 1) * span].copy_from_slice(&out);
            }
        }
        Ok(attns)
    }

    /// Output projection of the attention results, added into the residual stream.
    fn add_output_projection(&self, layer: &Layer, xs: &mut [Vec<f32>], attns: &[Vec<f32>]) -> Result<(), ModelError> {
        let n = xs.len();
        let aqs = attns.iter().map(|a| self.quantize(a)).collect::<Result<Vec<_>, _>>()?;
        let proj = self
            .run_region(vec![MatvecJob {
                matrix: layer.wo.clone(),
                first_row: 0,
                rows: self.config.n_embd,
                acts: aqs,
                bias: Some(Bias {
                    data: layer.bo.clone(),
                    offset: 0,
                }),
            }])?
            .remove(0);
        for (t, x) in xs.iter_mut().enumerate() {
            for (r, xi) in x.iter_mut().enumerate() {
                *xi += proj[r * n + t];
            }
        }
        Ok(())
    }
}
