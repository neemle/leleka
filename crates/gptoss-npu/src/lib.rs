//! NPU-assisted prefill of the gpt-oss decoder (experimental).
//!
//! The prompt goes through all layers layer after layer, as in the GPU prefill, but here the matrix products
//! (attention projections and the experts) are sent to the NPU service process (`leleka-npu-service`, the NPU
//! runtime) through a shared region, and everything else runs on the CPU in this process: normalisation, RoPE,
//! attention over a half-precision cache, the router, the expert activation, the weighted combine. The layer's
//! keys and values land in the CPU decoder's cache, which then decodes as usual.
//!
//! Numerics differ from the CPU decoder on purpose: the NPU multiplies half-precision activations (no 8-bit
//! activation quantisation) by the exactly expanded weights and accumulates in float, so results agree to
//! half-precision accuracy rather than bit for bit. This path is *experimental* until its quality gate passes.

pub mod client;
mod half;
mod par;

use client::{Client, Layout, Region, ServiceConfig, Spec};
use leleka_cpu_kernels::Dispatch;
use leleka_gptoss::{
    LayerCache, LayerView, Model, ModelError, PrefillAccelerator, SWIGLU_ALPHA, SWIGLU_LIMIT,
    State, ops,
};
use std::time::{Duration, Instant};

/// Rows per batch of prompt tokens unless changed (the service has graphs for up to 4096 rows).
pub const DEFAULT_BATCH: usize = 2048;
const MAX_ROWS: usize = 4096;

/// Where the time of the last prefill went.
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub tokens: usize,
    /// Waiting for the service (includes its weight expansion and the copies through the shared region).
    pub npu: Duration,
    pub attention: Duration,
    /// The rest of the CPU work (norms, RoPE, router, activation, conversions).
    pub other: Duration,
    /// `other` by step: norm and upload, projections to caches, attention upload, residual and router,
    /// residual add, expert gather, expert activation, expert combine.
    pub parts: [Duration; 8],
    pub total: Duration,
}

impl Timings {
    fn part(&mut self, i: usize, d: Duration) {
        self.other += d;
        self.parts[i] += d;
    }

    pub fn report(&self) -> String {
        let s = |d: Duration| d.as_secs_f64();
        format!(
            "{} tokens in {:.2} s: npu {:.2} | cpu attention {:.2} | cpu other {:.2} (norm+upload {:.2}, qkv to caches {:.2}, attention upload {:.2}, residual+router {:.2}, residual add {:.2}, expert gather {:.2}, expert activation {:.2}, expert combine {:.2})",
            self.tokens,
            s(self.total),
            s(self.npu),
            s(self.attention),
            s(self.other),
            s(self.parts[0]),
            s(self.parts[1]),
            s(self.parts[2]),
            s(self.parts[3]),
            s(self.parts[4]),
            s(self.parts[5]),
            s(self.parts[6]),
            s(self.parts[7])
        )
    }
}

/// Reports the memory that can be used without paging (the OS's "available" figure).
pub type MemoryProbe = Box<dyn Fn() -> Option<u64> + Send>;

pub struct NpuPrefill {
    client: Client,
    batch: usize,
    timings: Timings,
    /// A second service on another device whose results every product is compared with (debugging).
    shadow: Option<Client>,
    memory_probe: Option<MemoryProbe>,
    /// Round the activations through the CPU decoder's Q8_0 quantisation before the device sees them.
    quantize_activations: bool,
    dispatch: Dispatch,
    /// Scale shifts reported for the last product written to a region (by offset), applied when it is read.
    shifts: std::collections::HashMap<usize, Vec<u8>>,
}

/// A run of consecutive entries that all go to one expert (at most `MAX_ROWS` of them).
struct Chunk {
    ex: usize,
    start: usize,
    rows: usize,
}

fn fail(e: impl std::fmt::Display) -> ModelError {
    ModelError::Invalid(format!("NPU prefill: {e}"))
}

impl NpuPrefill {
    /// Start the service process and wait until its device is ready.
    pub fn start(config: &ServiceConfig, batch: usize) -> Result<Self, String> {
        let batch = batch.clamp(1, MAX_ROWS);
        let client = Client::start(config, batch)?;
        Ok(Self {
            client,
            batch,
            timings: Timings::default(),
            shadow: None,
            memory_probe: None,
            quantize_activations: false,
            dispatch: Dispatch::best(),
            shifts: std::collections::HashMap::new(),
        })
    }

    /// Compare every product with the same product on a second service (another device) and report the
    /// ones that differ (debugging).
    pub fn with_shadow(mut self, config: &ServiceConfig) -> Result<Self, String> {
        self.shadow = Some(Client::start(config, self.batch)?);
        Ok(self)
    }

    /// Round the activations through the CPU decoder's Q8_0 quantisation before the device sees them (the
    /// default feeds it the exact half-precision values: closer to the mathematical result, a little further
    /// from what the CPU decoder and llama.cpp compute).
    pub fn q8_activations(mut self) -> Self {
        self.quantize_activations = true;
        self
    }

    /// Run the CPU part of the NPU prefill (attention, activation, conversions) on at most `threads` threads (0: all
    /// cores; the default). The limit is process-wide. Leaving cores free matters when the GPU prefill runs at the
    /// same time, since its driver and weight-repacking threads need the CPU too.
    pub fn with_cpu_threads(self, threads: usize) -> Self {
        par::set_threads(threads);
        self
    }

    /// Admit an NPU prefill only while `probe` reports enough free memory for it (see
    /// [`NpuPrefill::estimate_bytes`]); otherwise the request is left to the CPU path.
    pub fn with_memory_probe(mut self, probe: MemoryProbe) -> Self {
        self.memory_probe = Some(probe);
        self
    }

    /// A conservative estimate of the memory a prefill of `tokens` tokens adds (the model's pages are shared
    /// with the service and already counted): the shared region, the expert-path float arrays of one batch (gate,
    /// up, activation, down, gathered inputs), the hidden states and caches of the whole prompt, the service's
    /// slots, and 512 MiB of headroom.
    pub fn estimate_bytes(&self, model: &Model, tokens: usize) -> u64 {
        let c = &model.config;
        let batch = self.batch.min(tokens);
        let entries = batch * c.n_expert_used;
        let arrays = 5 * entries * c.n_ff.max(c.n_embd) * 4;
        let hidden = tokens * c.n_embd * 4;
        let caches = 2 * tokens * c.kv_width() * 2;
        let slots = 256 << 20;
        (self.client.layout.total + arrays + hidden + caches + slots + (512 << 20)) as u64
    }

    pub fn device_name(&self) -> &str {
        self.client.device_name()
    }

    pub fn timings(&self) -> &Timings {
        &self.timings
    }

    /// As the [`PrefillAccelerator`] implementation, but returns the hidden state of every token.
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

    /// `rows` half floats from `region` as floats.
    fn fetch(&self, region: Region, rows: usize, width: usize) -> Result<Vec<f32>, ModelError> {
        let halves = self.client.get(region, rows * width).map_err(fail)?;
        let dispatch = self.dispatch;
        let mut out = vec![0.0f32; rows * width];
        par::for_chunks(&mut out, width * 16, |i, chunk| {
            let start = i * width * 16;
            dispatch
                .f16_to_f32(&halves[start..start + chunk.len()], chunk)
                .expect("equal lengths");
        });
        if let Some(shifts) = self.shifts.get(&region.offset) {
            scale_columns(&mut out, width, shifts);
        }
        Ok(out)
    }

    fn put_floats(
        &self,
        dispatch: &Dispatch,
        region: Region,
        values: &[f32],
    ) -> Result<(), ModelError> {
        let halves = halves_of(dispatch, values, self.quantize_activations);
        self.client.put(region, &halves).map_err(fail)
    }

    fn product(
        &mut self,
        name: &str,
        expert: Option<usize>,
        rows: usize,
        (k, n): (usize, usize),
        input: Region,
        out: Region,
    ) -> Result<(), ModelError> {
        let started = Instant::now();
        let shifts = self
            .client
            .product(name, expert, rows, n, input, out)
            .map_err(fail)?;
        match shifts {
            Some(s) => {
                self.shifts.insert(out.offset, s);
            }
            None => {
                self.shifts.remove(&out.offset);
            }
        }
        self.timings.npu += started.elapsed();
        if let Some(mut shadow) = self.shadow.take() {
            // debugging aid: the same product on a second device, compared
            let x = self.client.get(input, rows * k).map_err(fail)?;
            let ours = self.fetch(out, rows, n)?;
            let sl = shadow.layout;
            shadow.put(sl.input_a, &x).map_err(fail)?;
            let their_shifts = shadow
                .product(name, expert, rows, n, sl.input_a, sl.out[0])
                .map_err(fail)?;
            let halves = shadow.get(sl.out[0], rows * n).map_err(fail)?;
            let mut theirs = vec![0.0f32; rows * n];
            half::to_f32(&halves, &mut theirs);
            if let Some(s) = their_shifts {
                scale_columns(&mut theirs, n, &s);
            }
            let (mut num, mut den, mut bad) = (0f64, 0f64, 0usize);
            for (a, b) in ours.iter().zip(&theirs) {
                bad += usize::from(!a.is_finite());
                let d = f64::from(*a) - f64::from(*b);
                num += d * d;
                den += f64::from(*b) * f64::from(*b);
            }
            let mut inputs = vec![0.0f32; x.len()];
            half::to_f32(&x, &mut inputs);
            let worst_in = inputs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let rel = (num / den.max(1e-30)).sqrt();
            if rel > 5e-3 || bad > 0 {
                eprintln!(
                    "shadow: {name} expert {expert:?} rows {rows}: relative rms {rel:.2e}, {bad} non-finite, max |input| {worst_in:.1}"
                );
            }
            self.shadow = Some(shadow);
        }
        Ok(())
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
                    ops::rms_norm(
                        &xs[(b0 + t) * e..(b0 + t + 1) * e],
                        view.attn_norm,
                        c.rms_eps,
                        row,
                    )
                });
                self.put_floats(&dispatch, layout.input_a, &h)?;
                self.timings.part(0, t0.elapsed());
                self.product(
                    &name("attn_q"),
                    None,
                    m,
                    (e, qw),
                    layout.input_a,
                    layout.out[0],
                )?;
                self.product(
                    &name("attn_k"),
                    None,
                    m,
                    (e, kw),
                    layout.input_a,
                    layout.out[1],
                )?;
                self.product(
                    &name("attn_v"),
                    None,
                    m,
                    (e, kw),
                    layout.input_a,
                    layout.out[2],
                )?;
                let t1 = Instant::now();
                let mut q = self.fetch(layout.out[0], m, qw)?;
                let mut k = self.fetch(layout.out[1], m, kw)?;
                let mut v = self.fetch(layout.out[2], m, kw)?;
                for (data, width, bias) in [
                    (&mut q, qw, view.bq),
                    (&mut k, kw, view.bk),
                    (&mut v, kw, view.bv),
                ] {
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
                        attn[t * qw + kvh * group * hd..t * qw + (kvh + 1) * group * hd]
                            .copy_from_slice(&out);
                    }
                }
                self.timings.attention += t2.elapsed();

                // --- output projection and residual ---
                let t3 = Instant::now();
                self.put_floats(&dispatch, layout.input_a, &attn)?;
                self.timings.part(2, t3.elapsed());
                self.product(
                    &name("attn_output"),
                    None,
                    m,
                    (qw, e),
                    layout.input_a,
                    layout.out[3],
                )?;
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
                    ops::rms_norm(
                        &xs[(b0 + t) * e..(b0 + t + 1) * e],
                        view.post_norm,
                        c.rms_eps,
                        row,
                    )
                });
                let mut chosen: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m];
                par::for_chunks(&mut chosen, 8, |i, part| {
                    for (j, slot) in part.iter_mut().enumerate() {
                        let t = i * 8 + j;
                        let mut logits = vec![0.0f32; c.n_expert];
                        dispatch
                            .rows_dot(
                                &h2[t * e..(t + 1) * e],
                                view.router_w,
                                e,
                                c.n_expert,
                                &mut logits,
                            )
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
        Ok(Some(if all_hidden {
            xs
        } else {
            xs[(n - 1) * e..].to_vec()
        }))
    }

    /// All experts of one batch at once. The entries (token, expert pairs) are sorted by expert and gathered into
    /// one array in the shared region; the gate and up products of every expert go to the service as one batch,
    /// the activation runs on all cores, then the down products go as another batch. Because the service sees the
    /// whole list it prepares each product's weights while the device runs the one before it. Returns the
    /// weighted expert outputs per token (`m * e`).
    #[allow(clippy::too_many_arguments)] // the pieces of one layer step, passed explicitly
    fn experts(
        &mut self,
        dispatch: &Dispatch,
        view: &LayerView<'_>,
        layer: usize,
        per_expert: &[Vec<(usize, f32)>],
        h2f: &[u16],
        m: usize,
        (e, ff): (usize, usize),
    ) -> Result<Vec<f32>, ModelError> {
        let layout = self.client.layout;
        let t0 = Instant::now();
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let mut chunks: Vec<Chunk> = Vec::new();
        let mut entry_token: Vec<usize> = Vec::new();
        let mut entry_expert: Vec<usize> = Vec::new();
        let mut token_entries: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m];
        for (ex, list) in per_expert.iter().enumerate() {
            for rows in list.chunks(MAX_ROWS) {
                chunks.push(Chunk {
                    ex,
                    start: entry_token.len(),
                    rows: rows.len(),
                });
                for (t, w) in rows {
                    token_entries[*t].push((entry_token.len(), *w));
                    entry_token.push(*t);
                    entry_expert.push(ex);
                }
            }
        }
        let total = entry_token.len();
        let mut gathered = vec![0u16; total * e];
        par::for_chunks(&mut gathered, e, |i, row| {
            let t = entry_token[i];
            row.copy_from_slice(&h2f[t * e..(t + 1) * e]);
        });
        self.client
            .put_at(layout.expert[0].offset, &gathered)
            .map_err(fail)?;
        // result offsets: one product after the other inside each region
        let offsets = |region: usize, cols: usize| -> Vec<usize> {
            let mut at = layout.expert[region].offset;
            chunks
                .iter()
                .map(|c| {
                    let here = at;
                    at += client::out_stride(c.rows, cols);
                    here
                })
                .collect()
        };
        let (gate_at, up_at, down_at) = (offsets(1, ff), offsets(2, ff), offsets(4, e));
        let mut specs = Vec::with_capacity(chunks.len() * 2);
        for (c, ch) in chunks.iter().enumerate() {
            let input = layout.expert[0].offset + ch.start * e * 2;
            for (part, out) in [("ffn_gate_exps", gate_at[c]), ("ffn_up_exps", up_at[c])] {
                specs.push(Spec {
                    name: name(part),
                    expert: Some(ch.ex),
                    rows: ch.rows,
                    cols: ff,
                    input,
                    out,
                });
            }
        }
        self.timings.part(5, t0.elapsed());
        let t1 = Instant::now();
        let shifts = self.client.products(&specs).map_err(fail)?;
        self.timings.npu += t1.elapsed();

        let t2 = Instant::now();
        let gate_shifts: Vec<_> = shifts.iter().step_by(2).collect();
        let up_shifts: Vec<_> = shifts.iter().skip(1).step_by(2).collect();
        let mut gate = self.read_results(&chunks, &gate_at, ff, &gate_shifts)?;
        let mut up = self.read_results(&chunks, &up_at, ff, &up_shifts)?;
        par::for_chunks(&mut gate, ff, |i, row| {
            let b = &view.gate_b[entry_expert[i] * ff..(entry_expert[i] + 1) * ff];
            for (x, b) in row.iter_mut().zip(b) {
                *x += b;
            }
        });
        par::for_chunks(&mut up, ff, |i, row| {
            let b = &view.up_b[entry_expert[i] * ff..(entry_expert[i] + 1) * ff];
            for (x, b) in row.iter_mut().zip(b) {
                *x += b;
            }
        });
        let mut act = vec![0.0f32; total * ff];
        let rows_per = 16;
        par::for_chunks(&mut act, ff * rows_per, |i, out| {
            let first = i * rows_per;
            let count = out.len() / ff;
            dispatch
                .swiglu_oai(
                    &gate[first * ff..(first + count) * ff],
                    &up[first * ff..(first + count) * ff],
                    SWIGLU_ALPHA,
                    SWIGLU_LIMIT,
                    out,
                )
                .expect("activation kernel");
        });
        let halves = halves_of(dispatch, &act, self.quantize_activations);
        self.client
            .put_at(layout.expert[3].offset, &halves)
            .map_err(fail)?;
        let down_specs: Vec<Spec> = chunks
            .iter()
            .enumerate()
            .map(|(c, ch)| Spec {
                name: name("ffn_down_exps"),
                expert: Some(ch.ex),
                rows: ch.rows,
                cols: e,
                input: layout.expert[3].offset + ch.start * ff * 2,
                out: down_at[c],
            })
            .collect();
        self.timings.part(6, t2.elapsed());
        let t3 = Instant::now();
        let down_shifts = self.client.products(&down_specs).map_err(fail)?;
        self.timings.npu += t3.elapsed();

        let t4 = Instant::now();
        let down_refs: Vec<_> = down_shifts.iter().collect();
        let down = self.read_results(&chunks, &down_at, e, &down_refs)?;
        let mut moe = vec![0.0f32; m * e];
        par::for_chunks(&mut moe, e, |t, row| {
            for (idx, weight) in &token_entries[t] {
                let ex = entry_expert[*idx];
                let d = &down[idx * e..(idx + 1) * e];
                let bias = &view.down_b[ex * e..(ex + 1) * e];
                for ((m, d), b) in row.iter_mut().zip(d).zip(bias) {
                    *m += weight * (d + b);
                }
            }
        });
        self.timings.part(7, t4.elapsed());
        Ok(moe)
    }

    /// The results of a batch laid out chunk after chunk at `offsets`, as one `[entries][width]` array of floats
    /// with the scale shifts (if any) divided out.
    fn read_results(
        &self,
        chunks: &[Chunk],
        offsets: &[usize],
        width: usize,
        shifts: &[&Option<Vec<u8>>],
    ) -> Result<Vec<f32>, ModelError> {
        let dispatch = self.dispatch;
        let total: usize = chunks.iter().map(|c| c.rows).sum();
        let mut out = vec![0.0f32; total * width];
        for (c, ch) in chunks.iter().enumerate() {
            let halves = self
                .client
                .get_at(offsets[c], ch.rows * width)
                .map_err(fail)?;
            let dst = &mut out[ch.start * width..(ch.start + ch.rows) * width];
            let block = width * 16;
            par::for_chunks(dst, block, |i, chunk| {
                dispatch
                    .f16_to_f32(&halves[i * block..i * block + chunk.len()], chunk)
                    .expect("equal lengths");
            });
            if let Some(s) = shifts[c] {
                scale_columns(dst, width, s);
            }
        }
        Ok(out)
    }
}

impl PrefillAccelerator for NpuPrefill {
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
            return true;
        };
        let needed = self.estimate_bytes(model, tokens);
        let admitted = available >= needed;
        if !admitted {
            eprintln!(
                "leleka-gptoss-npu: NPU prefill of {tokens} tokens needs about {} MiB and {} MiB are available; using the CPU for this prompt",
                needed >> 20,
                available >> 20
            );
        }
        admitted
    }
}

/// Divide column `c` of the `width`-wide rows in `values` by `2^shifts[c]`.
fn scale_columns(values: &mut [f32], width: usize, shifts: &[u8]) {
    let factors: Vec<f32> = shifts.iter().map(|s| 2f32.powi(-i32::from(*s))).collect();
    par::for_chunks(values, width * 16, |_, chunk| {
        for row in chunk.chunks_exact_mut(width) {
            for (v, f) in row.iter_mut().zip(&factors) {
                *v *= f;
            }
        }
    });
}

/// Half-precision activations for the device. With `q8` the values first go through the CPU decoder's own 8-bit
/// activation quantisation (Q8_0 blocks, scale rounded to half) and back, so the product sees the same rounded
/// activations the CPU decoder and llama.cpp compute with and the paths differ only by the device's arithmetic.
fn halves_of(dispatch: &Dispatch, values: &[f32], q8: bool) -> Vec<u16> {
    let mut halves = vec![0u16; values.len()];
    let chunk = 4096; // a multiple of the 32-value block
    par::for_chunks(&mut halves, chunk, |i, out| {
        let src = &values[i * chunk..i * chunk + out.len()];
        if !q8 {
            dispatch.f32_to_f16(src, out).expect("equal lengths");
            return;
        }
        let mut blocks = vec![0u8; src.len() / 32 * 34];
        dispatch.quantize_q8_0(src, &mut blocks).expect("quantize");
        let mut back = vec![0.0f32; src.len()];
        for (block, row) in blocks
            .as_chunks::<34>()
            .0
            .iter()
            .zip(back.as_chunks_mut::<32>().0.iter_mut())
        {
            let mut scale = [0.0f32];
            half::to_f32(&[u16::from_le_bytes([block[0], block[1]])], &mut scale);
            for (v, q) in row.iter_mut().zip(&block[2..]) {
                *v = f32::from(*q as i8) * scale[0];
            }
        }
        dispatch.f32_to_f16(&back, out).expect("equal lengths");
    });
    halves
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_columns_are_divided_by_powers_of_two() {
        let mut v = vec![8.0f32, 8.0, 8.0, 4.0, 4.0, 4.0];
        scale_columns(&mut v, 3, &[0, 1, 3]);
        assert_eq!(v, vec![8.0, 4.0, 1.0, 4.0, 2.0, 0.5]);
    }
}
