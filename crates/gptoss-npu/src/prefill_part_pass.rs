//! The prefill pass over the layers of one chunk, with attention on the CPU.

#[allow(unused_imports)]
use super::*;

impl NpuPrefill {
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
        for (width, limit) in [(e, 3072), (ff, 3072), (qw, 4096)] {
            if width % 32 != 0 || width > limit {
                return Err(ModelError::Unsupported(format!(
                    "the NPU prefill handles layer widths in blocks of 32 up to {limit} here, not {width}"
                )));
            }
        }
        if c.n_expert_used * self.batch > 4 * self.batch {
            return Err(ModelError::Unsupported(format!(
                "the shared region has room for 4 experts per token, the model uses {}",
                c.n_expert_used
            )));
        }
        let layout: Layout = self.client.layout;
        let dispatch = *model.dispatch();
        let group = c.n_head / c.n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let half_hd = hd / 2;

        let mut xs = vec![0.0f32; n * e];
        for (t, row) in xs.chunks_exact_mut(e).enumerate() {
            model.embed(tokens[t], row)?;
        }
        let mut rotations = vec![(0.0f32, 0.0f32); n * half_hd];
        par::for_chunks(&mut rotations, half_hd, |t, r| {
            c.yarn.rotation((pos0 + t) as u32, hd, r)
        });

        for l in 0..c.blocks {
            let view = model.layer_view(l);
            let name = |part: &str| format!("blk.{l}.{part}.weight");
            let window = if c.is_sliding(l) { c.sliding_window } else { 0 };
            let positions = pos0 + n;
            let mut kc = vec![0u16; positions * kw];
            let mut vc = vec![0u16; positions * kw];
            if pos0 > 0 {
                let (k, v) = cache.prefix(l, pos0)?;
                kc[..pos0 * kw].copy_from_slice(&k);
                vc[..pos0 * kw].copy_from_slice(&v);
            }

            for b0 in (0..n).step_by(self.batch) {
                let m = self.batch.min(n - b0);
                let t0 = Instant::now();
                // --- attention: norm, projections ---
                let mut h = vec![0.0f32; m * e];
                par::for_chunks(&mut h, e, |t, row| {
                    ops::rms_norm(&xs[(b0 + t) * e..(b0 + t + 1) * e], view.attn_norm, c.rms_eps, row)
                });
                self.put_floats(&dispatch, layout.input_a, &h)?;
                self.timings.part(0, t0.elapsed());
                self.product(&name("attn_q"), None, m, (e, qw), layout.input_a, layout.out[0])?;
                self.product(&name("attn_k"), None, m, (e, kw), layout.input_a, layout.out[1])?;
                self.product(&name("attn_v"), None, m, (e, kw), layout.input_a, layout.out[2])?;
                let t1 = Instant::now();
                let mut q = self.fetch(layout.out[0], m, qw)?;
                let mut k = self.fetch(layout.out[1], m, kw)?;
                let mut v = self.fetch(layout.out[2], m, kw)?;
                for (data, width, bias) in [(&mut q, qw, view.bq), (&mut k, kw, view.bk), (&mut v, kw, view.bv)] {
                    par::for_chunks(data, width, |_, row| {
                        for (x, b) in row.iter_mut().zip(bias) {
                            *x += b;
                        }
                    });
                }
                par::for_chunks(&mut q, qw, |t, row| {
                    let rot = &rotations[(b0 + t) * half_hd..(b0 + t + 1) * half_hd];
                    for head in row.chunks_exact_mut(hd) {
                        ops::rope_neox(head, rot);
                    }
                });
                par::for_chunks(&mut k, kw, |t, row| {
                    let rot = &rotations[(b0 + t) * half_hd..(b0 + t + 1) * half_hd];
                    for head in row.chunks_exact_mut(hd) {
                        ops::rope_neox(head, rot);
                    }
                });
                let at = (pos0 + b0) * kw;
                for (cache, values) in [(&mut kc, &k), (&mut vc, &v)] {
                    par::for_chunks(&mut cache[at..at + m * kw], kw, |t, out| {
                        dispatch
                            .f32_to_f16(&values[t * kw..(t + 1) * kw], out)
                            .expect("equal lengths");
                    });
                }
                self.timings.part(1, t1.elapsed());

                // --- attention over the cache ---
                let t2 = Instant::now();
                let parts = par::dynamic(
                    m * c.n_head_kv,
                    || (Vec::<f32>::new(), Vec::<(usize, usize, Vec<f32>)>::new()),
                    |item, (scores, done)| {
                        let (t, kvh) = (item / c.n_head_kv, item % c.n_head_kv);
                        let pos = pos0 + b0 + t;
                        let first = if window != 0 {
                            (pos + 1).saturating_sub(window)
                        } else {
                            0
                        };
                        let attended = pos + 1 - first;
                        scores.resize(group * attended, 0.0);
                        let mut out = vec![0.0f32; group * hd];
                        let start = first * kw + kvh * hd;
                        let qs = t * qw + kvh * group * hd;
                        ops::attend_group_with_sink(
                            ops::Group {
                                queries: &q[qs..qs + group * hd],
                                sinks: &view.sinks[kvh * group..(kvh + 1) * group],
                                scale,
                            },
                            ops::KvRows {
                                keys: &kc[start..],
                                values: &vc[start..],
                                stride: kw,
                            },
                            attended,
                            &dispatch,
                            scores,
                            &mut out,
                        )
                        .expect("attention kernel");
                        done.push((t, kvh, out));
                    },
                );
                let mut attn = vec![0.0f32; m * qw];
                for (_, done) in parts {
                    for (t, kvh, out) in done {
                        attn[t * qw + kvh * group * hd..t * qw + (kvh + 1) * group * hd].copy_from_slice(&out);
                    }
                }
                self.timings.attention += t2.elapsed();

                // --- output projection and residual ---
                let t3 = Instant::now();
                self.put_floats(&dispatch, layout.input_a, &attn)?;
                self.timings.part(2, t3.elapsed());
                self.product(&name("attn_output"), None, m, (qw, e), layout.input_a, layout.out[3])?;
                let t4 = Instant::now();
                let proj = self.fetch(layout.out[3], m, e)?;
                par::for_chunks(&mut xs[b0 * e..(b0 + m) * e], e, |t, row| {
                    for ((x, p), b) in row.iter_mut().zip(&proj[t * e..(t + 1) * e]).zip(view.bo) {
                        *x += p + b;
                    }
                });

                // --- router ---
                let mut h2 = vec![0.0f32; m * e];
                par::for_chunks(&mut h2, e, |t, row| {
                    ops::rms_norm(&xs[(b0 + t) * e..(b0 + t + 1) * e], view.post_norm, c.rms_eps, row)
                });
                let mut chosen: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m];
                par::for_chunks(&mut chosen, 8, |i, part| {
                    for (j, slot) in part.iter_mut().enumerate() {
                        let t = i * 8 + j;
                        let mut logits = vec![0.0f32; c.n_expert];
                        dispatch
                            .rows_dot(&h2[t * e..(t + 1) * e], view.router_w, e, c.n_expert, &mut logits)
                            .expect("router kernel");
                        for (l, b) in logits.iter_mut().zip(view.router_b) {
                            *l += b;
                        }
                        *slot = ops::route_top_k(&logits, c.n_expert_used);
                    }
                });
                let h2f = halves_of(&dispatch, &h2, self.quantize_activations);
                let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
                for (t, picks) in chosen.iter().enumerate() {
                    for (ex, weight) in picks {
                        per_expert[*ex].push((t, *weight));
                    }
                }
                self.timings.part(3, t4.elapsed());

                // --- experts ---
                let moe = self.experts(&dispatch, &view, l, &per_expert, &h2f, m, (e, ff))?;
                let t5 = Instant::now();
                par::for_chunks(&mut xs[b0 * e..(b0 + m) * e], e, |t, row| {
                    for (x, d) in row.iter_mut().zip(&moe[t * e..(t + 1) * e]) {
                        *x += d;
                    }
                });
                self.timings.part(4, t5.elapsed());
            }

            cache.store(l, pos0, &kc[pos0 * kw..], &vc[pos0 * kw..]);
            if !progress((l + 1) as f64 / c.blocks as f64) {
                self.timings.total = started.elapsed();
                return Ok(None);
            }
        }
        self.timings.total = started.elapsed();
        Ok(Some(if all_hidden { xs } else { xs[(n - 1) * e..].to_vec() }))
    }
}
