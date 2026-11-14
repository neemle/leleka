//! The prefill pass over the layers of one chunk, with attention on the CPU.

use super::{
    Dispatch, Instant, LayerCache, LayerView, Layout, ModelError, NpuPrefill, PrefillJob, PrefillSpan, Timings, ops,
    par,
};
use leleka_gptoss::Config;

/// The keys and values of one layer for the positions `0..pos0 + tokens`, half precision, as the decoder holds them.
pub(super) struct KvBuffers {
    pub(super) kc: Vec<u16>,
    pub(super) vc: Vec<u16>,
}

impl KvBuffers {
    /// Buffers for `pos0 + n` positions of layer `l`, the first `pos0` filled from the cache.
    fn with_prefix(
        cache: &(impl LayerCache + ?Sized),
        l: usize,
        (pos0, n): (usize, usize),
        kw: usize,
    ) -> Result<Self, ModelError> {
        let positions = pos0 + n;
        let mut kv = Self {
            kc: vec![0u16; positions * kw],
            vc: vec![0u16; positions * kw],
        };
        if pos0 > 0 {
            let (k, v) = cache.prefix(l, pos0)?;
            kv.kc[..pos0 * kw].copy_from_slice(&k);
            kv.vc[..pos0 * kw].copy_from_slice(&v);
        }
        Ok(kv)
    }
}

/// The RoPE rotation of every position `pos0..pos0 + n`, `head_dim / 2` pairs each.
fn rotation_table(c: &Config, n: usize, pos0: usize) -> Vec<(f32, f32)> {
    let half_hd = c.head_dim / 2;
    let mut rotations = vec![(0.0f32, 0.0f32); n * half_hd];
    par::for_chunks(&mut rotations, half_hd, |t, r| {
        c.yarn.rotation((pos0 + t) as u32, c.head_dim, r)
    });
    rotations
}

impl NpuPrefill {
    /// Prefill `tokens` at positions `pos0..` reading the earlier rows from and storing this run's rows into `cache`
    /// layer by layer; returns the hidden state of the last token (of every token with `all_hidden`), or `None`
    /// when `progress` asked to stop. [`PrefillAccelerator::prefill`] is this with the decoder's own cache.
    pub fn prefill_part(
        &mut self,
        job: PrefillJob,
        progress: &mut (impl FnMut(f64) -> bool + ?Sized),
    ) -> Result<Option<Vec<f32>>, ModelError> {
        let PrefillJob { model, cache, span, all_hidden } = job;
        let PrefillSpan { tokens, pos0 } = span;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = Instant::now();
        self.timings = Timings::starting(tokens.len());
        let c = &model.config;
        let (e, n) = (c.n_embd, tokens.len());
        self.check_request(c, cache.capacity(), n, pos0)?;
        let mut xs = vec![0.0f32; n * e];
        for (t, row) in xs.chunks_exact_mut(e).enumerate() {
            model.embed(tokens[t], row)?;
        }
        let rotations = rotation_table(c, n, pos0);
        for l in 0..c.blocks {
            self.prefill_layer(&job, l, &rotations, &mut xs)?;
            if !progress((l + 1) as f64 / c.blocks as f64) {
                self.timings.total = started.elapsed();
                return Ok(None);
            }
        }
        self.timings.total = started.elapsed();
        Ok(Some(if all_hidden { xs } else { xs[(n - 1) * e..].to_vec() }))
    }

    /// The refusals of a prefill request: no tokens or no room, widths the service has no graph for, and a model
    /// whose experts per token exceed the shared region.
    fn check_request(&self, c: &Config, capacity: usize, n: usize, pos0: usize) -> Result<(), ModelError> {
        if n == 0 || pos0 + n > capacity {
            return Err(ModelError::ContextFull {
                position: pos0 + n,
                capacity,
            });
        }
        for (width, limit) in [(c.n_embd, 3072), (c.n_ff, 3072), (c.q_width(), 4096)] {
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
        Ok(())
    }

    /// One layer for the whole chunk, in batches of rows; the layer's new keys and values go to `cache`.
    fn prefill_layer(
        &mut self,
        job: &PrefillJob,
        l: usize,
        rotations: &[(f32, f32)],
        xs: &mut [f32],
    ) -> Result<(), ModelError> {
        let PrefillJob { model, cache, span: PrefillSpan { pos0, .. }, .. } = *job;
        let c = &model.config;
        let (kw, n) = (c.kv_width(), xs.len() / c.n_embd);
        let ctx = LayerCtx {
            c,
            view: model.layer_view(l),
            layout: self.client.layout,
            dispatch: *model.dispatch(),
            l,
            pos0,
            rotations,
        };
        let mut kv = KvBuffers::with_prefix(cache, l, (pos0, n), kw)?;
        for b0 in (0..n).step_by(self.batch) {
            let m = self.batch.min(n - b0);
            self.prefill_batch(&ctx, &mut kv, xs, (b0, m))?;
        }
        cache.store(l, pos0, &kv.kc[pos0 * kw..], &kv.vc[pos0 * kw..]);
        Ok(())
    }
}

/// What the stages of one layer share: the configuration, the weights, the service layout and the rotations.
pub(super) struct LayerCtx<'a> {
    pub(super) c: &'a Config,
    pub(super) view: LayerView<'a>,
    pub(super) layout: Layout,
    pub(super) dispatch: Dispatch,
    pub(super) l: usize,
    pub(super) pos0: usize,
    pub(super) rotations: &'a [(f32, f32)],
}

impl LayerCtx<'_> {
    /// The service's name of a weight of this layer.
    pub(super) fn name(&self, part: &str) -> String {
        format!("blk.{}.{part}.weight", self.l)
    }

    /// Sliding window of this layer, 0 when it attends to everything.
    pub(super) fn window(&self) -> usize {
        if self.c.is_sliding(self.l) {
            self.c.sliding_window
        } else {
            0
        }
    }

    /// The first attended position and the number of attended positions for a token at `pos`.
    pub(super) fn attended(&self, pos: usize) -> (usize, usize) {
        let window = self.window();
        let first = if window != 0 {
            (pos + 1).saturating_sub(window)
        } else {
            0
        };
        (first, pos + 1 - first)
    }

    /// Rotate every head of the `width`-wide rows of a batch that starts at row `b0` of the chunk.
    pub(super) fn rotate(&self, data: &mut [f32], width: usize, b0: usize) {
        let (hd, half_hd) = (self.c.head_dim, self.c.head_dim / 2);
        par::for_chunks(data, width, |t, row| {
            let rot = &self.rotations[(b0 + t) * half_hd..(b0 + t + 1) * half_hd];
            for head in row.chunks_exact_mut(hd) {
                ops::rope_neox(head, rot);
            }
        });
    }
}
