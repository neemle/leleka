//! The prefill pass over the layers on the iGPU and the packing of half-precision words.

#[allow(unused_imports)]
use super::*;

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
                let lw = rx
                    .recv()
                    .map_err(|_| ModelError::Invalid("the weight upload thread ended early".into()))??;
                if pos0 > 0 {
                    let (k, v) = cache.prefix(l, pos0)?;
                    gpu.write_u32(&kcache, 0, &pack_halves(&k)).map_err(gpu_error)?;
                    gpu.write_u32(&vcache, 0, &pack_halves(&v)).map_err(gpu_error)?;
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
                    rec.rope(&s.q, &rots[bi], m, c.n_head, hd).map_err(gpu_error)?;
                    rec.rope(&s.k, &rots[bi], m, c.n_head_kv, hd).map_err(gpu_error)?;
                    rec.kv_store(&s.k, &kcache, m, kw, pos0 + b0).map_err(gpu_error)?;
                    rec.kv_store(&s.v, &vcache, m, kw, pos0 + b0).map_err(gpu_error)?;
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
                    rec.quantize(&s.attn, m, qw, &s.act_attn).map_err(gpu_error)?;
                    rec.matmul_rows(&lw.wo, &s.act_attn, m, &xs[bi], Some(&lw.bo), true)
                        .map_err(gpu_error)?;
                    rec.rmsnorm_quant(&xs[bi], &lw.post_norm, c.rms_eps, m, e, &s.h, &s.act)
                        .map_err(gpu_error)?;
                    rec.router(&s.h, &lw.router_w, &lw.router_b, m, e, &s.ids, &s.weights)
                        .map_err(gpu_error)?;
                    rec.submit().map_err(gpu_error)?;
                    let chosen = gpu.read_u32_at(&s.ids, 0, m * c.n_expert_used).map_err(gpu_error)?;
                    self.timings.attention += t1.elapsed();

                    let t2 = Instant::now();
                    let plan = gpu.plan_moe(&chosen, c.n_expert_used, c.n_expert).map_err(gpu_error)?;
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
            gpu.read_f32_at(&xs[last], (m - 1) * e, e).map_err(gpu_error)?
        };
        self.timings.total = started.elapsed();
        Ok(Some(hidden))
    }
}

/// Two halves per word, the first in the low bits (the layout the kernels use).
pub(super) fn pack_halves(halves: &[u16]) -> Vec<u32> {
    halves
        .chunks(2)
        .map(|p| u32::from(p[0]) | (u32::from(*p.get(1).unwrap_or(&0)) << 16))
        .collect()
}

pub(super) fn unpack_halves(words: &[u32]) -> Vec<u16> {
    words
        .iter()
        .flat_map(|w| [(w & 0xFFFF) as u16, (w >> 16) as u16])
        .collect()
}
