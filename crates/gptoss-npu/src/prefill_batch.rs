//! The stages of one batch of rows through one layer: projections on the NPU, attention on the CPU, router,
//! experts.

use super::prefill_part_pass::{KvBuffers, LayerCtx};
use super::{Dispatch, Instant, ModelError, NpuPrefill, ProductRegions, ServiceTensor, halves_of, ops, par};

/// Add a bias row to every `width`-wide row of `data`.
fn add_bias(data: &mut [f32], width: usize, bias: &[f32]) {
    par::for_chunks(data, width, |_, row| {
        for (x, b) in row.iter_mut().zip(bias) {
            *x += b;
        }
    });
}

/// Convert the `width`-wide rows of `values` to half precision into the cache rows `cache`.
fn store_halves(dispatch: &Dispatch, cache: &mut [u16], values: &[f32], width: usize) {
    par::for_chunks(cache, width, |t, out| {
        dispatch
            .f32_to_f16(&values[t * width..(t + 1) * width], out)
            .expect("equal lengths");
    });
}

impl NpuPrefill {
    /// Rows `b0..b0 + m` of the chunk through one layer; `xs` is the residual stream of the whole chunk.
    pub(super) fn prefill_batch(
        &mut self,
        ctx: &LayerCtx,
        kv: &mut KvBuffers,
        xs: &mut [f32],
        span: (usize, usize),
    ) -> Result<(), ModelError> {
        let e = ctx.c.n_embd;
        self.qkv_products(ctx, xs, span)?;
        let q = self.qkv_to_caches(ctx, kv, span)?;
        let attn = self.attend_batch(ctx, kv, &q, span);
        let t4 = self.output_products(ctx, &attn, span.1)?;
        self.add_attention_residual(ctx, xs, span)?;
        let (per_expert, h2f) = self.route_batch(ctx, xs, span);
        self.timings.part(3, t4.elapsed());

        // --- experts ---
        let moe = self.experts(ctx, &per_expert, &h2f, span.1)?;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let t5 = Instant::now();
        par::for_chunks(&mut xs[span.0 * e..(span.0 + span.1) * e], e, |t, row| {
            for (x, d) in row.iter_mut().zip(&moe[t * e..(t + 1) * e]) {
                *x += d;
            }
        });
        self.timings.part(4, t5.elapsed());
        Ok(())
    }

    /// Attention norm of the batch, uploaded, and the Q, K and V products on the NPU.
    fn qkv_products(&mut self, ctx: &LayerCtx, xs: &[f32], (b0, m): (usize, usize)) -> Result<(), ModelError> {
        let t0 = Instant::now();
        let (e, qw, kw) = (ctx.c.n_embd, ctx.c.q_width(), ctx.c.kv_width());
        // --- attention: norm, projections ---
        let mut h = vec![0.0f32; m * e];
        par::for_chunks(&mut h, e, |t, row| {
            ops::rms_norm(
                &xs[(b0 + t) * e..(b0 + t + 1) * e],
                ctx.view.attn_norm,
                ctx.c.rms_eps,
                row,
            )
        });
        self.put_floats(&ctx.dispatch, ctx.layout.input_a, &h)?;
        self.timings.part(0, t0.elapsed());
        let layout = ctx.layout;
        let io = |i: usize| ProductRegions { input: layout.input_a, out: layout.out[i] };
        self.product(ServiceTensor { name: &ctx.name("attn_q"), expert: None }, m, (e, qw), io(0))?;
        self.product(ServiceTensor { name: &ctx.name("attn_k"), expert: None }, m, (e, kw), io(1))?;
        self.product(ServiceTensor { name: &ctx.name("attn_v"), expert: None }, m, (e, kw), io(2))
    }

    /// Fetch Q, K and V, add the biases, rotate Q and K and store K and V into the layer's half precision caches.
    /// Returns Q.
    fn qkv_to_caches(
        &mut self,
        ctx: &LayerCtx,
        kv: &mut KvBuffers,
        (b0, m): (usize, usize),
    ) -> Result<Vec<f32>, ModelError> {
        let (qw, kw) = (ctx.c.q_width(), ctx.c.kv_width());
        let t1 = Instant::now();
        let layout = ctx.layout;
        let mut q = self.fetch(layout.out[0], m, qw)?;
        let mut k = self.fetch(layout.out[1], m, kw)?;
        let mut v = self.fetch(layout.out[2], m, kw)?;
        for (data, width, bias) in [
            (&mut q, qw, ctx.view.bq),
            (&mut k, kw, ctx.view.bk),
            (&mut v, kw, ctx.view.bv),
        ] {
            add_bias(data, width, bias);
        }
        ctx.rotate(&mut q, qw, b0);
        ctx.rotate(&mut k, kw, b0);
        let at = (ctx.pos0 + b0) * kw;
        store_halves(&ctx.dispatch, &mut kv.kc[at..at + m * kw], &k, kw);
        store_halves(&ctx.dispatch, &mut kv.vc[at..at + m * kw], &v, kw);
        self.timings.part(1, t1.elapsed());
        Ok(q)
    }

    /// Attention over the cache for the rows of the batch, one work item per (row, KV head).
    fn attend_batch(&mut self, ctx: &LayerCtx, kv: &KvBuffers, q: &[f32], (b0, m): (usize, usize)) -> Vec<f32> {
        let (hd, qw) = (ctx.c.head_dim, ctx.c.q_width());
        let group = ctx.c.n_head / ctx.c.n_head_kv;
        // --- attention over the cache ---
        let t2 = Instant::now();
        let batch = AttendedBatch { caches: kv, queries: q, first_row: b0 };
        let parts = par::dynamic(
            m * ctx.c.n_head_kv,
            || (Vec::<f32>::new(), Vec::<(usize, usize, Vec<f32>)>::new()),
            |item, (scores, done)| done.push(attend_item(ctx, &batch, item, scores)),
        );
        let mut attn = vec![0.0f32; m * qw];
        for (_, done) in parts {
            for (t, kvh, out) in done {
                attn[t * qw + kvh * group * hd..t * qw + (kvh + 1) * group * hd].copy_from_slice(&out);
            }
        }
        self.timings.attention += t2.elapsed();
        attn
    }

    /// Upload the attention result and start the output projection; returns when the residual phase begins.
    fn output_products(&mut self, ctx: &LayerCtx, attn: &[f32], m: usize) -> Result<Instant, ModelError> {
        // --- output projection and residual ---
        let t3 = Instant::now();
        self.put_floats(&ctx.dispatch, ctx.layout.input_a, attn)?;
        self.timings.part(2, t3.elapsed());
        let (qw, e) = (ctx.c.q_width(), ctx.c.n_embd);
        let tensor = ServiceTensor { name: &ctx.name("attn_output"), expert: None };
        let io = ProductRegions { input: ctx.layout.input_a, out: ctx.layout.out[3] };
        self.product(tensor, m, (qw, e), io)?;
        Ok(Instant::now())
    }

    /// Add the output projection and its bias to the residual stream.
    fn add_attention_residual(
        &mut self,
        ctx: &LayerCtx,
        xs: &mut [f32],
        (b0, m): (usize, usize),
    ) -> Result<(), ModelError> {
        let e = ctx.c.n_embd;
        let proj = self.fetch(ctx.layout.out[3], m, e)?;
        par::for_chunks(&mut xs[b0 * e..(b0 + m) * e], e, |t, row| {
            for ((x, p), b) in row.iter_mut().zip(&proj[t * e..(t + 1) * e]).zip(ctx.view.bo) {
                *x += p + b;
            }
        });
        Ok(())
    }

    /// The router: the experts each row picks, grouped as (row, weight) per expert, and the half precision
    /// activations the experts read.
    fn route_batch(&self, ctx: &LayerCtx, xs: &[f32], (b0, m): (usize, usize)) -> (Vec<Vec<(usize, f32)>>, Vec<u16>) {
        let (c, e) = (ctx.c, ctx.c.n_embd);
        // --- router ---
        let mut h2 = vec![0.0f32; m * e];
        par::for_chunks(&mut h2, e, |t, row| {
            ops::rms_norm(&xs[(b0 + t) * e..(b0 + t + 1) * e], ctx.view.post_norm, c.rms_eps, row)
        });
        let mut chosen: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m];
        par::for_chunks(&mut chosen, 8, |i, part| {
            for (j, slot) in part.iter_mut().enumerate() {
                let t = i * 8 + j;
                *slot = route_row(ctx, &h2[t * e..(t + 1) * e]);
            }
        });
        let h2f = halves_of(&ctx.dispatch, &h2, self.quantize_activations);
        let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
        for (t, picks) in chosen.iter().enumerate() {
            for (ex, weight) in picks {
                per_expert[*ex].push((t, *weight));
            }
        }
        (per_expert, h2f)
    }
}

/// The experts one normalised row is routed to, with their weights.
fn route_row(ctx: &LayerCtx, h: &[f32]) -> Vec<(usize, f32)> {
    let c = ctx.c;
    let mut logits = vec![0.0f32; c.n_expert];
    ctx.dispatch
        .rows_dot(
            h,
            ctx.view.router_w,
            leleka_cpu_kernels::RowsShape {
                stride: c.n_embd,
                n: c.n_expert,
            },
            &mut logits,
        )
        .expect("router kernel");
    for (l, b) in logits.iter_mut().zip(ctx.view.router_b) {
        *l += b;
    }
    ops::route_top_k(&logits, c.n_expert_used)
}

/// What the attention of a batch reads: the layer's caches, the batch's queries and its first row.
#[derive(Clone, Copy)]
struct AttendedBatch<'a> {
    caches: &'a KvBuffers,
    queries: &'a [f32],
    first_row: usize,
}

/// The query heads of one KV head for one row of the batch, attended together: (row, KV head, output).
fn attend_item(
    ctx: &LayerCtx,
    batch: &AttendedBatch,
    item: usize,
    scores: &mut Vec<f32>,
) -> (usize, usize, Vec<f32>) {
    let AttendedBatch { caches: kv, queries: q, first_row: b0 } = *batch;
    let c = ctx.c;
    let (hd, kw) = (c.head_dim, c.kv_width());
    let group = c.n_head / c.n_head_kv;
    let (t, kvh) = (item / c.n_head_kv, item % c.n_head_kv);
    let (first, attended) = ctx.attended(ctx.pos0 + b0 + t);
    scores.resize(group * attended, 0.0);
    let mut out = vec![0.0f32; group * hd];
    let start = first * kw + kvh * hd;
    ops::attend_group_with_sink(
        query_group(ctx, q, t, kvh),
        kv_rows(kv, start, kw, attended),
        &ctx.dispatch,
        scores,
        &mut out,
    )
    .expect("attention kernel");
    (t, kvh, out)
}

/// The query heads of KV head `kvh` for batch row `t`, which are adjacent in `q`, with their sinks.
fn query_group<'a>(ctx: &'a LayerCtx<'_>, q: &'a [f32], t: usize, kvh: usize) -> ops::Group<'a> {
    let c = ctx.c;
    let (hd, group) = (c.head_dim, c.n_head / c.n_head_kv);
    let qs = t * c.q_width() + kvh * group * hd;
    ops::Group {
        queries: &q[qs..qs + group * hd],
        sinks: &ctx.view.sinks[kvh * group..(kvh + 1) * group],
        scale: 1.0 / (hd as f32).sqrt(),
    }
}

/// The cached keys and values from position offset `start`.
fn kv_rows(kv: &KvBuffers, start: usize, stride: usize, n: usize) -> ops::KvRows<'_> {
    ops::KvRows {
        keys: &kv.kc[start..],
        values: &kv.vc[start..],
        stride,
        n,
    }
}
