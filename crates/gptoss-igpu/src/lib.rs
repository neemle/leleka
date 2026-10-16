//! Prefill of the gpt-oss decoder on the integrated GPU (STRA-219).
//!
//! The prompt goes through all layers on the GPU, layer after layer: one layer's weights are repacked and
//! uploaded, every batch of prompt tokens runs through that layer, and the layer's keys and values come back
//! as half-precision rows for the CPU decoder's cache ([`State::store_kv`]). So only one layer of weights is
//! resident on the GPU at a time and the hidden states of the prompt stay there between layers. The CPU
//! then computes the output projection of the last token and decodes as usual, from the cache this
//! produced.
//!
//! The kernels follow the CPU decoder's arithmetic (same quantization of activations, same half-precision
//! cache, same tables) but sum in other orders, so results agree to float accuracy and an occasional
//! quantization step, not bit for bit: this path is *experimental* until its teacher-forced quality gate
//! passes (`benchmarks/quality`).

use leleka_gptoss::{
    Kind, LayerCache, LayerView, Model, ModelError, PrefillAccelerator, SWIGLU_ALPHA, SWIGLU_LIMIT,
    State, WeightView,
};
use leleka_igpu::{
    AttentionShape, Buf, Gpu, GpuActivations, GpuError, GpuMatrix, SwigluParams, WeightKind,
};
use std::time::{Duration, Instant};

/// Prompt tokens per GPU batch unless changed with [`GpuPrefill::with_batch`].
pub const DEFAULT_BATCH: usize = 512;

/// Where the time of the last prefill went (wall clock, summed over layers and batches).
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub tokens: usize,
    /// Repacking and uploading weights.
    pub upload: Duration,
    /// Attention half of the layers (norm, projections, attention, router), including the wait for it.
    pub attention: Duration,
    /// Expert half (grouped products, activation, combine), including the wait for it.
    pub experts: Duration,
    /// Reading the keys and values back into the CPU cache.
    pub readback: Duration,
    pub total: Duration,
}

impl Timings {
    pub fn report(&self) -> String {
        let s = |d: Duration| d.as_secs_f64();
        format!(
            "{} tokens in {:.2} s: upload {:.2} | attention {:.2} | experts {:.2} | readback {:.2}",
            self.tokens,
            s(self.total),
            s(self.upload),
            s(self.attention),
            s(self.experts),
            s(self.readback)
        )
    }
}

pub struct GpuPrefill {
    gpu: Gpu,
    batch: usize,
    timings: Timings,
    /// Free memory in bytes, when the caller can tell (see [`GpuPrefill::with_memory_probe`]).
    memory_probe: Option<MemoryProbe>,
    refused: usize,
}

/// Reports the memory that can be used without paging (the OS's "available" figure).
pub type MemoryProbe = Box<dyn Fn() -> Option<u64> + Send>;

fn gpu_error(e: GpuError) -> ModelError {
    ModelError::Invalid(format!("GPU: {e}"))
}

fn upload(gpu: &Gpu, w: &WeightView<'_>) -> Result<GpuMatrix, ModelError> {
    let kind = match w.kind {
        Kind::Q8_0 => WeightKind::Q8_0,
        Kind::Mxfp4 => WeightKind::Mxfp4,
    };
    gpu.upload_matrix(kind, w.rows, w.cols, w.data)
        .map_err(gpu_error)
}

/// One layer's weights on the GPU.
struct GpuLayer {
    attn_norm: Buf,
    wq: GpuMatrix,
    wk: GpuMatrix,
    wv: GpuMatrix,
    wo: GpuMatrix,
    bq: Buf,
    bk: Buf,
    bv: Buf,
    bo: Buf,
    sinks: Buf,
    post_norm: Buf,
    router_w: Buf,
    router_b: Buf,
    gate: GpuMatrix,
    up: GpuMatrix,
    down: GpuMatrix,
    gate_b: Buf,
    up_b: Buf,
    down_b: Buf,
}

impl GpuLayer {
    fn new(gpu: &Gpu, v: &LayerView<'_>) -> Result<Self, ModelError> {
        Ok(Self {
            attn_norm: gpu.buf_f32(v.attn_norm),
            wq: upload(gpu, &v.wq)?,
            wk: upload(gpu, &v.wk)?,
            wv: upload(gpu, &v.wv)?,
            wo: upload(gpu, &v.wo)?,
            bq: gpu.buf_f32(v.bq),
            bk: gpu.buf_f32(v.bk),
            bv: gpu.buf_f32(v.bv),
            bo: gpu.buf_f32(v.bo),
            sinks: gpu.buf_f32(v.sinks),
            post_norm: gpu.buf_f32(v.post_norm),
            router_w: gpu.buf_f32(v.router_w),
            router_b: gpu.buf_f32(v.router_b),
            gate: upload(gpu, &v.gate)?,
            up: upload(gpu, &v.up)?,
            down: upload(gpu, &v.down)?,
            gate_b: gpu.buf_f32(v.gate_b),
            up_b: gpu.buf_f32(v.up_b),
            down_b: gpu.buf_f32(v.down_b),
        })
    }
}

/// Buffers reused by every batch of every layer.
struct Scratch {
    h: Buf,
    act: GpuActivations,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    act_attn: GpuActivations,
    ids: Buf,
    weights: Buf,
    gate: Buf,
    up: Buf,
    act_ff: GpuActivations,
    down: Buf,
}

impl GpuPrefill {
    /// Open the GPU. Fails when there is none (or only a software adapter).
    pub fn new() -> Result<Self, GpuError> {
        Ok(Self {
            gpu: Gpu::new()?,
            batch: DEFAULT_BATCH,
            timings: Timings::default(),
            memory_probe: None,
            refused: 0,
        })
    }

    /// Prompt tokens per GPU batch (larger batches reuse each uploaded weight over more tokens; the
    /// scratch buffers grow with it).
    pub fn with_batch(mut self, tokens: usize) -> Self {
        self.batch = tokens.max(1);
        self
    }

    /// Admit a GPU prefill only while `probe` reports enough free memory for it (see
    /// [`GpuPrefill::estimate_bytes`]); otherwise the request is left to the CPU path. The GPU's memory is the
    /// system's memory, so an unrestricted prefill could push the model's pages out.
    pub fn with_memory_probe(mut self, probe: MemoryProbe) -> Self {
        self.memory_probe = Some(probe);
        self
    }

    /// Prefills refused for lack of memory so far.
    pub fn refused(&self) -> usize {
        self.refused
    }

    /// A conservative estimate of the memory a prefill of `tokens` tokens uses: two layers of weights (one in
    /// use, one being built) plus the largest matrix while it is repacked, the batch scratch buffers, the
    /// hidden states, the key and value caches of one layer, and 512 MiB of headroom.
    pub fn estimate_bytes(&self, model: &Model, tokens: usize) -> u64 {
        let c = &model.config;
        let layer = model.layer_view(0);
        let matrices = [
            &layer.wq,
            &layer.wk,
            &layer.wv,
            &layer.wo,
            &layer.gate,
            &layer.up,
            &layer.down,
        ];
        let layer_bytes: usize = matrices.iter().map(|m| m.data.len()).sum();
        let largest = matrices.iter().map(|m| m.data.len()).max().unwrap_or(0);
        let batch = self.batch.min(tokens);
        let entries = batch * c.n_expert_used;
        let scratch = 4
            * (batch * (2 * c.n_embd + 3 * c.q_width() + 2 * c.kv_width())
                + entries * (2 * c.n_ff + c.n_embd));
        let hidden = tokens * c.n_embd * 4;
        let caches = tokens * c.kv_width() * 2 * 2;
        (2 * layer_bytes + largest + scratch + hidden + caches + (1024 << 20)) as u64
    }

    pub fn adapter_name(&self) -> String {
        self.gpu.adapter_name()
    }

    /// Timings of the most recent prefill.
    pub fn timings(&self) -> &Timings {
        &self.timings
    }

    /// The kernels are written for gpt-oss-20b's shapes; reject anything else up front.
    fn check(model: &Model) -> Result<(), ModelError> {
        let c = &model.config;
        let ok = c.head_dim == 64
            && c.n_head == c.n_head_kv * 8
            && c.n_expert == leleka_igpu::ROUTER_EXPERTS
            && c.n_expert_used == leleka_igpu::ROUTER_USED
            && c.n_embd.is_multiple_of(32)
            && c.n_ff.is_multiple_of(32);
        if ok {
            Ok(())
        } else {
            Err(ModelError::Unsupported(
                "the GPU prefill is written for head dimension 64, 8 query heads per KV head and 32 experts with 4 used".into(),
            ))
        }
    }

    fn scratch(&self, model: &Model) -> Result<Scratch, ModelError> {
        let c = &model.config;
        let (e, qw, kw, ff) = (c.n_embd, c.q_width(), c.kv_width(), c.n_ff);
        let b = self.batch;
        let g = &self.gpu;
        let entries = b * c.n_expert_used;
        Ok(Scratch {
            h: g.zeros(b * e),
            act: g.new_activations(b, e).map_err(gpu_error)?,
            q: g.zeros(b * qw),
            k: g.zeros(b * kw),
            v: g.zeros(b * kw),
            attn: g.zeros(b * qw),
            act_attn: g.new_activations(b, qw).map_err(gpu_error)?,
            ids: g.zeros(entries),
            weights: g.zeros(entries),
            gate: g.zeros(entries * ff),
            up: g.zeros(entries * ff),
            act_ff: g.new_activations(entries, ff).map_err(gpu_error)?,
            down: g.zeros(entries * e),
        })
    }
}

impl PrefillAccelerator for GpuPrefill {
    fn prefill(
        &mut self,
        model: &Model,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
        progress: &mut dyn FnMut(f64) -> bool,
    ) -> Result<Option<Vec<f32>>, ModelError> {
        self.prefill_part(model, state, tokens, pos0, progress, false)
    }
    fn admit(&mut self, model: &Model, tokens: usize) -> bool {
        let Some(probe) = self.memory_probe.as_ref() else {
            return true;
        };
        let Some(available) = probe() else {
            return true; // the probe cannot tell: do not block the GPU on that
        };
        let needed = self.estimate_bytes(model, tokens);
        let admitted = available >= needed;
        if !admitted {
            self.refused += 1;
            eprintln!(
                "leleka-gptoss-igpu: GPU prefill of {tokens} tokens needs about {} MiB and {} MiB are available; using the CPU for this prompt",
                needed >> 20,
                available >> 20
            );
        }
        admitted
    }
}

impl GpuPrefill {
    /// As the [`PrefillAccelerator`] implementation, but returns the hidden states of every token
    /// (`tokens.len() * n_embd` floats) instead of the last one only; for quality evaluation.
    pub fn prefill_all_hidden(
        &mut self,
        model: &Model,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<f32>, ModelError> {
        Ok(self
            .prefill_part(model, state, tokens, pos0, &mut |_| true, true)?
            .expect("not cancelled"))
    }

    /// Prefill `tokens` at positions `pos0..` reading the earlier rows from and storing this run's rows into `cache`
    /// layer by layer; returns the hidden state of the last token (of every token with `all_hidden`), or `None`
    /// when `progress` asked to stop. [`PrefillAccelerator::prefill`] is this with the decoder's own cache.
    pub fn prefill_part(
        &mut self,
        model: &Model,
        cache: &dyn LayerCache,
        tokens: &[u32],
        pos0: usize,
        progress: &mut dyn FnMut(f64) -> bool,
        all_hidden: bool,
    ) -> Result<Option<Vec<f32>>, ModelError> {
        Self::check(model)?;
        let started = Instant::now();
        self.timings = Timings {
            tokens: tokens.len(),
            ..Timings::default()
        };
        let c = &model.config;
        let (e, hd, qw, kw, ff) = (c.n_embd, c.head_dim, c.q_width(), c.kv_width(), c.n_ff);
        let n = tokens.len();
        if n == 0 || pos0 + n > cache.capacity() {
            return Err(ModelError::ContextFull {
                position: pos0 + n,
                capacity: cache.capacity(),
            });
        }
        let gpu = &self.gpu;

        // embeddings and rotation tables, one buffer per batch
        let batches: Vec<(usize, usize)> = (0..n)
            .step_by(self.batch)
            .map(|b0| (b0, self.batch.min(n - b0)))
            .collect();
        let mut xs = Vec::with_capacity(batches.len());
        let mut rots = Vec::with_capacity(batches.len());
        for (b0, m) in &batches {
            let mut x = vec![0.0f32; m * e];
            for (t, row) in x.chunks_exact_mut(e).enumerate() {
                model.embed(tokens[b0 + t], row)?;
            }
            xs.push(gpu.buf_f32(&x));
            let mut table = vec![0.0f32; m * hd];
            for t in 0..*m {
                let mut pairs = vec![(0.0f32, 0.0f32); hd / 2];
                c.yarn.rotation((pos0 + b0 + t) as u32, hd, &mut pairs);
                for (i, (cos, sin)) in pairs.iter().enumerate() {
                    table[t * hd + 2 * i] = *cos;
                    table[t * hd + 2 * i + 1] = *sin;
                }
            }
            rots.push(gpu.buf_f32(&table));
        }

        let s = self.scratch(model)?;
        let positions = pos0 + n;
        let kcache = gpu.zeros(positions * kw / 2);
        let vcache = gpu.zeros(positions * kw / 2);
        let scale = 1.0 / (hd as f32).sqrt();
        let activation = SwigluParams {
            alpha: SWIGLU_ALPHA,
            limit: SWIGLU_LIMIT,
        };

        // The next layer's weights are repacked and uploaded by a second thread while this one drives the GPU
        // through the current layer (a rendezvous channel keeps at most two layers resident).
        let completed = std::thread::scope(|scope| -> Result<bool, ModelError> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<GpuLayer, ModelError>>(0);
            scope.spawn(move || {
                for l in 0..c.blocks {
                    if tx.send(GpuLayer::new(gpu, &model.layer_view(l))).is_err() {
                        break;
                    }
                }
            });
            for l in 0..c.blocks {
                let t0 = Instant::now();
                let lw = rx.recv().map_err(|_| {
                    ModelError::Invalid("the weight upload thread ended early".into())
                })??;
                if pos0 > 0 {
                    let (k, v) = cache.prefix(l, pos0)?;
                    gpu.write_u32(&kcache, 0, &pack_halves(&k))
                        .map_err(gpu_error)?;
                    gpu.write_u32(&vcache, 0, &pack_halves(&v))
                        .map_err(gpu_error)?;
                }
                self.timings.upload += t0.elapsed();
                let window = if c.is_sliding(l) { c.sliding_window } else { 0 };

                for (bi, (b0, m)) in batches.iter().enumerate() {
                    let (b0, m) = (*b0, *m);
                    let t1 = Instant::now();
                    let mut rec = gpu.recorder();
                    rec.rmsnorm_quant(&xs[bi], &lw.attn_norm, c.rms_eps, m, e, &s.h, &s.act)
                        .map_err(gpu_error)?;
                    rec.matmul_rows(&lw.wq, &s.act, m, &s.q, Some(&lw.bq), false)
                        .map_err(gpu_error)?;
                    rec.matmul_rows(&lw.wk, &s.act, m, &s.k, Some(&lw.bk), false)
                        .map_err(gpu_error)?;
                    rec.matmul_rows(&lw.wv, &s.act, m, &s.v, Some(&lw.bv), false)
                        .map_err(gpu_error)?;
                    rec.rope(&s.q, &rots[bi], m, c.n_head, hd)
                        .map_err(gpu_error)?;
                    rec.rope(&s.k, &rots[bi], m, c.n_head_kv, hd)
                        .map_err(gpu_error)?;
                    rec.kv_store(&s.k, &kcache, m, kw, pos0 + b0)
                        .map_err(gpu_error)?;
                    rec.kv_store(&s.v, &vcache, m, kw, pos0 + b0)
                        .map_err(gpu_error)?;
                    rec.attention(
                        AttentionShape {
                            m,
                            pos0: pos0 + b0,
                            window,
                            kv_width: kw,
                            q_width: qw,
                            scale,
                        },
                        &s.q,
                        &kcache,
                        &vcache,
                        &lw.sinks,
                        &s.attn,
                    )
                    .map_err(gpu_error)?;
                    rec.quantize(&s.attn, m, qw, &s.act_attn)
                        .map_err(gpu_error)?;
                    rec.matmul_rows(&lw.wo, &s.act_attn, m, &xs[bi], Some(&lw.bo), true)
                        .map_err(gpu_error)?;
                    rec.rmsnorm_quant(&xs[bi], &lw.post_norm, c.rms_eps, m, e, &s.h, &s.act)
                        .map_err(gpu_error)?;
                    rec.router(&s.h, &lw.router_w, &lw.router_b, m, e, &s.ids, &s.weights)
                        .map_err(gpu_error)?;
                    rec.submit().map_err(gpu_error)?;
                    let chosen = gpu
                        .read_u32_at(&s.ids, 0, m * c.n_expert_used)
                        .map_err(gpu_error)?;
                    self.timings.attention += t1.elapsed();

                    let t2 = Instant::now();
                    let plan = gpu
                        .plan_moe(&chosen, c.n_expert_used, c.n_expert)
                        .map_err(gpu_error)?;
                    let entries = plan.entries();
                    let mut rec = gpu.recorder();
                    rec.moe_matmul(&lw.gate, &s.act, &plan, true, Some(&lw.gate_b), &s.gate)
                        .map_err(gpu_error)?;
                    rec.moe_matmul(&lw.up, &s.act, &plan, true, Some(&lw.up_b), &s.up)
                        .map_err(gpu_error)?;
                    rec.swiglu_quant(&s.gate, &s.up, entries, ff, activation, &s.act_ff)
                        .map_err(gpu_error)?;
                    rec.moe_matmul(&lw.down, &s.act_ff, &plan, false, Some(&lw.down_b), &s.down)
                        .map_err(gpu_error)?;
                    rec.moe_combine(&s.down, &plan, &s.weights, &xs[bi], e)
                        .map_err(gpu_error)?;
                    rec.submit().map_err(gpu_error)?;
                    self.timings.experts += t2.elapsed();
                }

                let t3 = Instant::now();
                let first = pos0 * kw / 2;
                let words = n * kw / 2;
                let keys = gpu.read_u32_at(&kcache, first, words).map_err(gpu_error)?;
                let values = gpu.read_u32_at(&vcache, first, words).map_err(gpu_error)?;
                cache.store(l, pos0, &unpack_halves(&keys), &unpack_halves(&values));
                self.timings.readback += t3.elapsed();
                if !progress((l + 1) as f64 / c.blocks as f64) {
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
        if !completed {
            self.timings.total = started.elapsed();
            return Ok(None);
        }

        let hidden = if all_hidden {
            let mut all = Vec::with_capacity(n * e);
            for (x, (_, m)) in xs.iter().zip(&batches) {
                all.extend(gpu.read_f32_at(x, 0, m * e).map_err(gpu_error)?);
            }
            all
        } else {
            let (last, m) = (xs.len() - 1, batches[batches.len() - 1].1);
            gpu.read_f32_at(&xs[last], (m - 1) * e, e)
                .map_err(gpu_error)?
        };
        self.timings.total = started.elapsed();
        Ok(Some(hidden))
    }
}

/// Two halves per word, the first in the low bits (the layout the kernels use).
fn pack_halves(halves: &[u16]) -> Vec<u32> {
    halves
        .chunks(2)
        .map(|p| u32::from(p[0]) | (u32::from(*p.get(1).unwrap_or(&0)) << 16))
        .collect()
}

fn unpack_halves(words: &[u32]) -> Vec<u16> {
    words
        .iter()
        .flat_map(|w| [(w & 0xFFFF) as u16, (w >> 16) as u16])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_round_trip_through_words() {
        let halves = [1u16, 2, 0xFFFF, 0x8000, 7, 9];
        assert_eq!(unpack_halves(&pack_halves(&halves)), halves);
        assert_eq!(pack_halves(&[0x1234, 0xABCD]), vec![0xABCD_1234]);
    }
}
