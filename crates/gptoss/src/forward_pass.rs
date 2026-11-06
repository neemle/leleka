//! The forward pass of one token through every layer.

#[allow(unused_imports)]
use super::*;

impl Model {
    /// Run `tokens` (positions `pos0..`) through all layers as one batch and return the final hidden state of
    /// every token (empty for no tokens). The tokens are appended to the cached ones.
    #[allow(unused_assignments)] // the last `lap!` resets a timer nobody reads
    pub(super) fn forward_hidden(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let c = &self.config;
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= c.vocab) {
            return Err(ModelError::TokenOutOfRange(*bad));
        }
        if pos0 + n > state.capacity {
            return Err(ModelError::ContextFull {
                position: pos0 + n - 1,
                capacity: state.capacity,
            });
        }
        if pos0 > state.tokens.len() {
            return Err(ModelError::Invalid(format!(
                "position {pos0} leaves a gap after the {} cached tokens",
                state.tokens.len()
            )));
        }
        let (e, hd) = (c.n_embd, c.head_dim);
        let (qw, kw) = (c.q_width(), c.kv_width());
        let group = c.n_head / c.n_head_kv;

        let row_bytes = self.embd.row_bytes();
        let mut xs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|token| {
                let mut x = vec![0.0f32; e];
                dequantize_q8_0_row(
                    &self.embd.data()[*token as usize * row_bytes..(*token as usize + 1) * row_bytes],
                    &mut x,
                );
                x
            })
            .collect();
        let rotations: Vec<Vec<(f32, f32)>> = (0..n)
            .map(|t| {
                let mut r = vec![(0.0f32, 0.0f32); hd / 2];
                c.yarn.rotation((pos0 + t) as u32, hd, &mut r);
                r
            })
            .collect();
        let mut h = vec![0.0f32; e];
        let mut lap_start = std::time::Instant::now();
        macro_rules! lap {
            ($field:ident) => {
                state.profile.$field += lap_start.elapsed();
                lap_start = std::time::Instant::now();
            };
        }

        for (l, layer) in self.layers.iter().enumerate() {
            // --- attention: region 1 computes Q, K and V of every token together ---
            let mut hqs = Vec::with_capacity(n);
            for x in &xs {
                ops::rms_norm(x, &layer.attn_norm, c.rms_eps, &mut h);
                hqs.push(self.quantize(&h)?);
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
            let (q_out, k_out, v_out) = (qkv.next().unwrap(), qkv.next().unwrap(), qkv.next().unwrap());
            lap!(qkv_region);
            let mut qs = vec![0.0f32; n * qw];
            {
                let mut kc = state.k[l].write().expect("KV cache lock");
                let mut vc = state.v[l].write().expect("KV cache lock");
                for t in 0..n {
                    let q_t = &mut qs[t * qw..(t + 1) * qw];
                    for (r, slot) in q_t.iter_mut().enumerate() {
                        *slot = q_out[r * n + t];
                    }
                    for head in q_t.chunks_exact_mut(hd) {
                        ops::rope_neox(head, &rotations[t]);
                    }
                    let p = pos0 + t;
                    let mut k_t: Vec<f32> = (0..kw).map(|r| k_out[r * n + t]).collect();
                    let v_t: Vec<f32> = (0..kw).map(|r| v_out[r * n + t]).collect();
                    for head in k_t.chunks_exact_mut(hd) {
                        ops::rope_neox(head, &rotations[t]);
                    }
                    // the cache holds half precision, as llama.cpp's default does
                    self.dispatch
                        .f32_to_f16(&k_t, &mut kc[p * kw..(p + 1) * kw])
                        .map_err(|e| ModelError::Invalid(format!("cache conversion: {e}")))?;
                    self.dispatch
                        .f32_to_f16(&v_t, &mut vc[p * kw..(p + 1) * kw])
                        .map_err(|e| ModelError::Invalid(format!("cache conversion: {e}")))?;
                }
            }
            // region 2: attention, one work item per (token, KV head); the query heads that share a KV
            // head are computed together
            let qs = Arc::new(qs);
            let (kc, vc) = (state.k[l].clone(), state.v[l].clone());
            let sinks = layer.sinks.clone();
            let counter = ChunkCounter::new(n * c.n_head_kv);
            let (n_head_kv, window, sliding) = (c.n_head_kv, c.sliding_window, c.is_sliding(l));
            let dispatch = self.dispatch;
            let parts: Vec<AttentionParts> = self.pool.broadcast(move |_| {
                let kc = kc.read().expect("KV cache lock");
                let vc = vc.read().expect("KV cache lock");
                let mut done = Vec::new();
                let mut scores = Vec::new();
                while let Some(item) = counter.claim() {
                    let (t, kvh) = (item / n_head_kv, item % n_head_kv);
                    let pos = pos0 + t;
                    let first = if sliding { (pos + 1).saturating_sub(window) } else { 0 };
                    let attended = pos + 1 - first;
                    scores.resize(group * attended, 0.0f32);
                    let mut out = vec![0.0f32; group * hd];
                    let start = first * kw + kvh * hd;
                    // the query heads kvh * group .. (kvh + 1) * group are adjacent in `qs`
                    let query_start = t * qw + kvh * group * hd;
                    ops::attend_group_with_sink(
                        ops::Group {
                            queries: &qs[query_start..query_start + group * hd],
                            sinks: &sinks[kvh * group..(kvh + 1) * group],
                            scale: 1.0 / (hd as f32).sqrt(),
                        },
                        ops::KvRows {
                            keys: &kc[start..],
                            values: &vc[start..],
                            stride: kw,
                        },
                        attended,
                        &dispatch,
                        &mut scores,
                        &mut out,
                    )
                    .map_err(|e| ModelError::Invalid(format!("attention kernel: {e}")))?;
                    done.push((t, kvh, out));
                }
                Ok(done)
            });
            let mut attns = vec![vec![0.0f32; qw]; n];
            for part in parts {
                for (t, kvh, out) in part? {
                    attns[t][kvh * group * hd..(kvh + 1) * group * hd].copy_from_slice(&out);
                }
            }
            lap!(attention);
            let aqs = attns.iter().map(|a| self.quantize(a)).collect::<Result<Vec<_>, _>>()?;
            let proj = self
                .run_region(vec![MatvecJob {
                    matrix: layer.wo.clone(),
                    first_row: 0,
                    rows: e,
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

            lap!(o_region);
            // --- mixture of experts: tokens are grouped by expert so each expert is read once ---
            let mut hqs = Vec::with_capacity(n);
            let mut chosen: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
            for x in &xs {
                ops::rms_norm(x, &layer.post_norm, c.rms_eps, &mut h);
                let mut logits = vec![0.0f32; c.n_expert];
                self.dispatch
                    .rows_dot(&h, &layer.router_w, e, c.n_expert, &mut logits)
                    .map_err(|err| ModelError::Invalid(format!("router kernel: {err}")))?;
                for (slot, bias) in logits.iter_mut().zip(&layer.router_b) {
                    *slot += bias;
                }
                chosen.push(ops::route_top_k(&logits, c.n_expert_used));
                hqs.push(self.quantize(&h)?);
            }
            // (token, slot) pairs routed to each expert, and each pair's index within its expert
            let mut per_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c.n_expert];
            let mut index_in_expert = vec![vec![0usize; c.n_expert_used]; n];
            for (t, picks) in chosen.iter().enumerate() {
                for (slot, (ex, _)) in picks.iter().enumerate() {
                    index_in_expert[t][slot] = per_expert[*ex].len();
                    per_expert[*ex].push((t, slot));
                }
            }
            let active: Vec<usize> = (0..c.n_expert).filter(|ex| !per_expert[*ex].is_empty()).collect();
            state.profile.experts_read += active.len() as u64;
            // region 3: gate and up of every active expert, for the tokens routed to it
            let mut jobs = Vec::new();
            for ex in &active {
                let acts: Vec<Arc<Act>> = per_expert[*ex].iter().map(|(t, _)| hqs[*t].clone()).collect();
                for (m, b) in [(&layer.gate, &layer.gate_b), (&layer.up, &layer.up_b)] {
                    jobs.push(MatvecJob {
                        matrix: m.clone(),
                        first_row: ex * c.n_ff,
                        rows: c.n_ff,
                        acts: acts.clone(),
                        bias: Some(Bias {
                            data: b.clone(),
                            offset: ex * c.n_ff,
                        }),
                    });
                }
            }
            lap!(router);
            let gu = self.run_region(jobs)?;
            lap!(gateup_region);
            // activation per (expert, token), then region 4: all down projections
            let mut down_jobs = Vec::new();
            for (i, ex) in active.iter().enumerate() {
                let (gate, up) = (&gu[2 * i], &gu[2 * i + 1]);
                let na = per_expert[*ex].len();
                let mut acts = Vec::with_capacity(na);
                let mut act = vec![0.0f32; c.n_ff];
                for a in 0..na {
                    // the products come out as [row][token]: with one token the columns are contiguous
                    let kernel = |g: &[f32], u: &[f32], out: &mut [f32]| {
                        self.dispatch
                            .swiglu_oai(g, u, SWIGLU_ALPHA, SWIGLU_LIMIT, out)
                            .map_err(|err| ModelError::Invalid(format!("activation kernel: {err}")))
                    };
                    if na == 1 {
                        kernel(gate, up, &mut act)?;
                    } else {
                        let g: Vec<f32> = (0..c.n_ff).map(|r| gate[r * na + a]).collect();
                        let u: Vec<f32> = (0..c.n_ff).map(|r| up[r * na + a]).collect();
                        kernel(&g, &u, &mut act)?;
                    }
                    acts.push(self.quantize(&act)?);
                }
                down_jobs.push(MatvecJob {
                    matrix: layer.down.clone(),
                    first_row: ex * e,
                    rows: e,
                    acts,
                    bias: Some(Bias {
                        data: layer.down_b.clone(),
                        offset: ex * e,
                    }),
                });
            }
            lap!(activation);
            let downs = self.run_region(down_jobs)?;
            let mut active_slot = vec![usize::MAX; c.n_expert];
            for (i, ex) in active.iter().enumerate() {
                active_slot[*ex] = i;
            }
            for (t, x) in xs.iter_mut().enumerate() {
                let mut moe = vec![0.0f32; e];
                for (slot, (ex, weight)) in chosen[t].iter().enumerate() {
                    let down = &downs[active_slot[*ex]];
                    let na = per_expert[*ex].len();
                    let a = index_in_expert[t][slot];
                    for (r, m) in moe.iter_mut().enumerate() {
                        *m += weight * down[r * na + a];
                    }
                }
                for (xi, m) in x.iter_mut().zip(&moe) {
                    *xi += m;
                }
            }
            lap!(down_region);
        }

        state.profile.tokens += n as u32;
        state.tokens.truncate(pos0);
        state.tokens.extend_from_slice(tokens);
        Ok(xs)
    }
}
