//! One prefill run on the iGPU: the uploaded inputs, the scratch buffers and the layer loop.

use super::prefill_pass::{pack_halves, unpack_halves};
use super::{
    AttentionBufs, AttentionShape, Buf, CombineBufs, Gpu, GpuLayer, GpuMatrix, Instant, KvStoreShape, LayerCache,
    Model, ModelError, MoePlan, NormBufs, NormShape, Operands, ProductOutput, RopeShape, RouterBufs, SWIGLU_ALPHA,
    SWIGLU_LIMIT, Scratch, SwigluBufs, SwigluParams, Timings, gpu_error,
};
use leleka_gptoss::Config;
use leleka_igpu::Recorder;
use std::sync::mpsc::{Receiver, SyncSender};

/// One batch of the chunk: its index, its first row and its rows.
#[derive(Clone, Copy)]
struct BatchSpan {
    batch_index: usize,
    first_row: usize,
    row_count: usize,
}

/// The batches of the chunk (first row, rows) with their embeddings and rotation tables on the GPU.
pub(super) struct Inputs {
    batches: Vec<(usize, usize)>,
    xs: Vec<Buf>,
    rots: Vec<Buf>,
}

/// The cos/sin table of `m` rows starting at position `pos`, interleaved per head dimension pair.
fn rotation_table(c: &Config, pos: usize, m: usize) -> Vec<f32> {
    let hd = c.head_dim;
    let mut table = vec![0.0f32; m * hd];
    for t in 0..m {
        let mut pairs = vec![(0.0f32, 0.0f32); hd / 2];
        c.yarn.rotation((pos + t) as u32, hd, &mut pairs);
        for (i, (cos, sin)) in pairs.iter().enumerate() {
            table[t * hd + 2 * i] = *cos;
            table[t * hd + 2 * i + 1] = *sin;
        }
    }
    table
}

/// Embeddings and rotation tables, one buffer per batch.
pub(super) fn upload_inputs(
    gpu: &Gpu,
    model: &Model,
    tokens: &[u32],
    pos0: usize,
    batch: usize,
) -> Result<Inputs, ModelError> {
    let c = &model.config;
    let n = tokens.len();
    let batches: Vec<(usize, usize)> = (0..n).step_by(batch).map(|b0| (b0, batch.min(n - b0))).collect();
    let mut xs = Vec::with_capacity(batches.len());
    let mut rots = Vec::with_capacity(batches.len());
    for (b0, m) in &batches {
        let mut x = vec![0.0f32; m * c.n_embd];
        for (t, row) in x.chunks_exact_mut(c.n_embd).enumerate() {
            model.embed(tokens[b0 + t], row)?;
        }
        xs.push(gpu.buf_f32(&x));
        rots.push(gpu.buf_f32(&rotation_table(c, pos0 + b0, *m)));
    }
    Ok(Inputs { batches, xs, rots })
}

/// Everything the layer loop shares: the device, the inputs, the scratch buffers and the layer's KV caches.
pub(super) struct PrefillRun<'a> {
    gpu: &'a Gpu,
    c: &'a Config,
    inputs: Inputs,
    s: Scratch,
    kcache: Buf,
    vcache: Buf,
    pos0: usize,
    n: usize,
}

/// A rendezvous channel keeps at most two layers resident.
type LayerReceiver = Receiver<Result<GpuLayer, ModelError>>;

/// The next layer's weights, repacked and uploaded by the uploader thread.
fn next_layer(rx: &LayerReceiver) -> Result<GpuLayer, ModelError> {
    rx.recv()
        .map_err(|_| ModelError::Invalid("the weight upload thread ended early".into()))?
}

/// The uploader thread: every layer's weights, in order, until the receiver is gone.
fn upload_layers(gpu: &Gpu, model: &Model, tx: SyncSender<Result<GpuLayer, ModelError>>) {
    for l in 0..model.config.blocks {
        if tx.send(GpuLayer::new(gpu, &model.layer_view(l))).is_err() {
            break;
        }
    }
}

impl<'a> PrefillRun<'a> {
    pub(super) fn new(gpu: &'a Gpu, c: &'a Config, (inputs, s): (Inputs, Scratch), (pos0, n): (usize, usize)) -> Self {
        let positions = pos0 + n;
        Self {
            gpu,
            c,
            inputs,
            s,
            kcache: gpu.zeros(positions * c.kv_width() / 2),
            vcache: gpu.zeros(positions * c.kv_width() / 2),
            pos0,
            n,
        }
    }

    /// All layers; false when `progress` asked to stop. The next layer's weights are repacked and uploaded by a
    /// second thread while this one drives the GPU through the current layer.
    pub(super) fn layers(
        &self,
        model: &Model,
        cache: &(impl LayerCache + ?Sized),
        progress: &mut impl FnMut(f64) -> bool,
        timings: &mut Timings,
    ) -> Result<bool, ModelError> {
        let (gpu, blocks) = (self.gpu, self.c.blocks);
        std::thread::scope(|scope| -> Result<bool, ModelError> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<GpuLayer, ModelError>>(0);
            scope.spawn(move || upload_layers(gpu, model, tx));
            for l in 0..blocks {
                // Measurement timer, not decision logic (instant-now exception in architecture.json).
                let t0 = Instant::now();
                let lw = next_layer(&rx)?;
                self.load_prefix(cache, l)?;
                timings.upload += t0.elapsed();
                self.run_layer(&lw, l, timings)?;
                self.store_layer(cache, l, timings)?;
                if !progress((l + 1) as f64 / blocks as f64) {
                    return Ok(false);
                }
            }
            Ok(true)
        })
    }

    /// The earlier rows of layer `l` into the KV caches.
    fn load_prefix(&self, cache: &(impl LayerCache + ?Sized), l: usize) -> Result<(), ModelError> {
        if self.pos0 > 0 {
            let (k, v) = cache.prefix(l, self.pos0)?;
            self.gpu
                .write_u32(&self.kcache, 0, &pack_halves(&k))
                .map_err(gpu_error)?;
            self.gpu
                .write_u32(&self.vcache, 0, &pack_halves(&v))
                .map_err(gpu_error)?;
        }
        Ok(())
    }

    /// The run's new keys and values of layer `l` back to `cache`.
    fn store_layer(
        &self,
        cache: &(impl LayerCache + ?Sized),
        l: usize,
        timings: &mut Timings,
    ) -> Result<(), ModelError> {
        let t3 = Instant::now();
        let kw = self.c.kv_width();
        let first = self.pos0 * kw / 2;
        let words = self.n * kw / 2;
        let keys = self.gpu.read_u32_at(&self.kcache, first, words).map_err(gpu_error)?;
        let values = self.gpu.read_u32_at(&self.vcache, first, words).map_err(gpu_error)?;
        cache.store(l, self.pos0, &unpack_halves(&keys), &unpack_halves(&values));
        timings.readback += t3.elapsed();
        Ok(())
    }

    /// Every batch through layer `l`: attention and router, then the experts.
    fn run_layer(&self, lw: &GpuLayer, l: usize, timings: &mut Timings) -> Result<(), ModelError> {
        let window = if self.c.is_sliding(l) { self.c.sliding_window } else { 0 };
        for (bi, (b0, m)) in self.inputs.batches.iter().enumerate() {
            let t1 = Instant::now();
            let chosen = self.attend_and_route(lw, bi, (*b0, *m), window)?;
            timings.attention += t1.elapsed();
            let t2 = Instant::now();
            self.run_experts(lw, bi, &chosen)?;
            timings.experts += t2.elapsed();
        }
        Ok(())
    }

    /// Attention and the router for one batch; returns the experts chosen for every row.
    fn attend_and_route(
        &self,
        lw: &GpuLayer,
        bi: usize,
        (b0, m): (usize, usize),
        window: usize,
    ) -> Result<Vec<u32>, ModelError> {
        let gpu = self.gpu;
        let mut rec = gpu.recorder();
        self.record_projections(&mut rec, lw, bi, m)?;
        self.record_rope_and_cache(&mut rec, bi, (b0, m))?;
        self.record_attention(&mut rec, lw, BatchSpan { batch_index: bi, first_row: b0, row_count: m }, window)?;
        rec.submit().map_err(gpu_error)?;
        gpu.read_u32_at(&self.s.ids, 0, m * self.c.n_expert_used)
            .map_err(gpu_error)
    }

    /// Attention norm and the Q, K and V projections.
    fn record_projections(&self, rec: &mut Recorder, lw: &GpuLayer, bi: usize, m: usize) -> Result<(), ModelError> {
        let (c, s) = (self.c, &self.s);
        let norm = NormBufs { x: &self.inputs.xs[bi], weight: &lw.attn_norm, normalized: &s.h, act: &s.act };
        let shape = NormShape { epsilon: c.rms_eps, row_count: m, width: c.n_embd };
        rec.rmsnorm_quant(norm, shape).map_err(gpu_error)?;
        let q = ProductOutput { out: &s.q, bias: Some(&lw.bq) };
        self.record_projection(rec, &lw.wq, q, m)?;
        let k = ProductOutput { out: &s.k, bias: Some(&lw.bk) };
        self.record_projection(rec, &lw.wk, k, m)?;
        let v = ProductOutput { out: &s.v, bias: Some(&lw.bv) };
        self.record_projection(rec, &lw.wv, v, m)
    }

    /// The first `row_count` rows of the normalized activations times `weights`, with bias, into `output`.
    fn record_projection(
        &self,
        rec: &mut Recorder,
        weights: &GpuMatrix,
        output: ProductOutput,
        row_count: usize,
    ) -> Result<(), ModelError> {
        let operands = Operands { w: weights, a: &self.s.act };
        rec.matmul_rows(operands, row_count, output, false).map_err(gpu_error)
    }

    /// RoPE on Q and K, then K and V into the caches.
    fn record_rope_and_cache(&self, rec: &mut Recorder, bi: usize, (b0, m): (usize, usize)) -> Result<(), ModelError> {
        let (c, s) = (self.c, &self.s);
        let (hd, kw) = (c.head_dim, c.kv_width());
        let rot = &self.inputs.rots[bi];
        let rope_shape = |head_count| RopeShape { token_count: m, head_count, head_dim: hd };
        rec.rope(&s.q, rot, rope_shape(c.n_head)).map_err(gpu_error)?;
        rec.rope(&s.k, rot, rope_shape(c.n_head_kv)).map_err(gpu_error)?;
        let store = KvStoreShape { row_count: m, kv_width: kw, first_position: self.pos0 + b0 };
        rec.kv_store(&s.k, &self.kcache, store).map_err(gpu_error)?;
        rec.kv_store(&s.v, &self.vcache, store).map_err(gpu_error)
    }

    /// Attention over the caches, the output projection (added to the residual) and the router.
    fn record_attention(
        &self,
        rec: &mut Recorder,
        lw: &GpuLayer,
        batch: BatchSpan,
        window: usize,
    ) -> Result<(), ModelError> {
        let BatchSpan { batch_index: bi, first_row: b0, row_count: m } = batch;
        let (c, s) = (self.c, &self.s);
        let (qw, kw) = (c.q_width(), c.kv_width());
        let shape = AttentionShape {
            m,
            pos0: self.pos0 + b0,
            window,
            kv_width: kw,
            q_width: qw,
            scale: 1.0 / (c.head_dim as f32).sqrt(),
        };
        let bufs = AttentionBufs {
            queries: &s.q,
            keys: &self.kcache,
            values: &self.vcache,
            sinks: &lw.sinks,
            out: &s.attn,
        };
        rec.attention(shape, bufs).map_err(gpu_error)?;
        rec.quantize(&s.attn, m, qw, &s.act_attn).map_err(gpu_error)?;
        self.record_output_and_router(rec, lw, (bi, m))
    }

    /// The output projection added to the residual, the post-attention norm of the residual and the router.
    fn record_output_and_router(
        &self,
        rec: &mut Recorder,
        lw: &GpuLayer,
        (bi, m): (usize, usize),
    ) -> Result<(), ModelError> {
        let (c, s) = (self.c, &self.s);
        let x = &self.inputs.xs[bi];
        let ops = Operands { w: &lw.wo, a: &s.act_attn };
        let io = ProductOutput { out: x, bias: Some(&lw.bo) };
        rec.matmul_rows(ops, m, io, true).map_err(gpu_error)?;
        let norm = NormBufs { x, weight: &lw.post_norm, normalized: &s.h, act: &s.act };
        let shape = NormShape { epsilon: c.rms_eps, row_count: m, width: c.n_embd };
        rec.rmsnorm_quant(norm, shape).map_err(gpu_error)?;
        let bufs = RouterBufs {
            h: &s.h,
            weights: &lw.router_w,
            bias: &lw.router_b,
            ids: &s.ids,
            expert_weights: &s.weights,
        };
        rec.router(bufs, m, c.n_embd).map_err(gpu_error)
    }

    /// The expert products of one batch for the experts `chosen`, combined into the residual.
    fn run_experts(&self, lw: &GpuLayer, bi: usize, chosen: &[u32]) -> Result<(), ModelError> {
        let (gpu, c, s) = (self.gpu, self.c, &self.s);
        let plan = gpu.plan_moe(chosen, c.n_expert_used, c.n_expert).map_err(gpu_error)?;
        let mut rec = gpu.recorder();
        self.record_expert_products(&mut rec, lw, &plan)?;
        let bufs = CombineBufs { down: &s.down, expert_weights: &s.weights, x: &self.inputs.xs[bi] };
        rec.moe_combine(&plan, bufs, c.n_embd).map_err(gpu_error)?;
        rec.submit().map_err(gpu_error)
    }

    /// The gate and up products, the activation and the down product of the experts of `plan`.
    fn record_expert_products(&self, rec: &mut Recorder, lw: &GpuLayer, plan: &MoePlan) -> Result<(), ModelError> {
        let (s, ff) = (&self.s, self.c.n_ff);
        let activation = SwigluParams {
            alpha: SWIGLU_ALPHA,
            limit: SWIGLU_LIMIT,
        };
        let gate = ProductOutput { out: &s.gate, bias: Some(&lw.gate_b) };
        let ops = Operands { w: &lw.gate, a: &s.act };
        rec.moe_matmul(ops, plan, true, gate).map_err(gpu_error)?;
        let up = ProductOutput { out: &s.up, bias: Some(&lw.up_b) };
        let ops = Operands { w: &lw.up, a: &s.act };
        rec.moe_matmul(ops, plan, true, up).map_err(gpu_error)?;
        let bufs = SwigluBufs { gate: &s.gate, up: &s.up, act: &s.act_ff };
        rec.swiglu_quant(bufs, plan.entries(), ff, activation)
            .map_err(gpu_error)?;
        let down = ProductOutput { out: &s.down, bias: Some(&lw.down_b) };
        let ops = Operands { w: &lw.down, a: &s.act_ff };
        rec.moe_matmul(ops, plan, false, down).map_err(gpu_error)
    }

    /// The hidden state of the last token, or of every token.
    pub(super) fn read_hidden(&self, all_hidden: bool) -> Result<Vec<f32>, ModelError> {
        let e = self.c.n_embd;
        let Inputs { batches, xs, .. } = &self.inputs;
        if all_hidden {
            let mut all = Vec::with_capacity(self.n * e);
            for (x, (_, m)) in xs.iter().zip(batches) {
                all.extend(self.gpu.read_f32_at(x, 0, m * e).map_err(gpu_error)?);
            }
            Ok(all)
        } else {
            let (last, m) = (xs.len() - 1, batches[batches.len() - 1].1);
            self.gpu.read_f32_at(&xs[last], (m - 1) * e, e).map_err(gpu_error)
        }
    }
}
