//! The expert products of one layer through the service and reading their results.

use super::prefill_part_pass::LayerCtx;
use super::{
    Chunk, Dispatch, Instant, LayerView, Layout, MAX_ROWS, ModelError, NpuPrefill, SWIGLU_ALPHA, SWIGLU_LIMIT, Spec,
    client, fail, halves_of, par, scale_columns,
};

/// The (token, expert) entries of a batch sorted by expert, cut into runs of at most `MAX_ROWS`.
struct ExpertPlan {
    chunks: Vec<Chunk>,
    entry_token: Vec<usize>,
    entry_expert: Vec<usize>,
    /// Per token: its entries (index into the sorted entries) with the router weight.
    token_entries: Vec<Vec<(usize, f32)>>,
}

impl ExpertPlan {
    fn new(per_expert: &[Vec<(usize, f32)>], m: usize) -> Self {
        let mut plan = Self {
            chunks: Vec::new(),
            entry_token: Vec::new(),
            entry_expert: Vec::new(),
            token_entries: vec![Vec::new(); m],
        };
        for (ex, list) in per_expert.iter().enumerate() {
            for rows in list.chunks(MAX_ROWS) {
                plan.chunks.push(Chunk {
                    ex,
                    start: plan.entry_token.len(),
                    rows: rows.len(),
                });
                for (t, w) in rows {
                    plan.token_entries[*t].push((plan.entry_token.len(), *w));
                    plan.entry_token.push(*t);
                    plan.entry_expert.push(ex);
                }
            }
        }
        plan
    }
}

/// Where each chunk's result goes in expert region `region`: one product after the other.
fn result_offsets(layout: &Layout, chunks: &[Chunk], region: usize, cols: usize) -> Vec<usize> {
    let mut at = layout.expert[region].offset;
    chunks
        .iter()
        .map(|c| {
            let here = at;
            at += client::out_stride(c.rows, cols);
            here
        })
        .collect()
}

/// Where the gate, up and down results of every chunk go in the shared region.
struct ResultOffsets {
    gate: Vec<usize>,
    up: Vec<usize>,
    down: Vec<usize>,
}

impl ResultOffsets {
    fn new(layout: &Layout, chunks: &[Chunk], (e, ff): (usize, usize)) -> Self {
        Self {
            gate: result_offsets(layout, chunks, 1, ff),
            up: result_offsets(layout, chunks, 2, ff),
            down: result_offsets(layout, chunks, 4, e),
        }
    }
}

/// Add each entry's expert bias to its row.
fn add_expert_bias(data: &mut [f32], ff: usize, entry_expert: &[usize], bias: &[f32]) {
    par::for_chunks(data, ff, |i, row| {
        let b = &bias[entry_expert[i] * ff..(entry_expert[i] + 1) * ff];
        for (x, b) in row.iter_mut().zip(b) {
            *x += b;
        }
    });
}

impl NpuPrefill {
    /// All experts of one batch at once. The entries (token, expert pairs) are sorted by expert and gathered into
    /// one array in the shared region; the gate and up products of every expert go to the service as one batch,
    /// the activation runs on all cores, then the down products go as another batch. Because the service sees the
    /// whole list it prepares each product's weights while the device runs the one before it. Returns the
    /// weighted expert outputs per token (`m * e`).
    pub(super) fn experts(
        &mut self,
        ctx: &LayerCtx,
        per_expert: &[Vec<(usize, f32)>],
        h2f: &[u16],
        m: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let (dispatch, view, layer) = (&ctx.dispatch, &ctx.view, ctx.l);
        let (e, ff) = (ctx.c.n_embd, ctx.c.n_ff);
        let layout = self.client.layout;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let t0 = Instant::now();
        let plan = ExpertPlan::new(per_expert, m);
        self.put_gathered(&plan, h2f, e)?;
        let at = ResultOffsets::new(&layout, &plan.chunks, (e, ff));
        let specs = gate_up_specs(&layout, layer, &plan.chunks, (&at.gate, &at.up), (e, ff));
        self.timings.part(5, t0.elapsed());
        let shifts = self.timed_products(&specs)?;
        let t2 = Instant::now();
        let act = self.activation(ctx, &plan, (&at.gate, &at.up), &shifts)?;
        self.put_activations(dispatch, &act)?;
        let down_specs = down_specs(&layout, layer, &plan.chunks, &at.down, (e, ff));
        self.timings.part(6, t2.elapsed());
        let down_shifts = self.timed_products(&down_specs)?;
        let t4 = Instant::now();
        let down = self.read_down(&plan.chunks, &at.down, &down_shifts, e)?;
        let moe = combine_down(&plan, view, &down, m, e);
        self.timings.part(7, t4.elapsed());
        Ok(moe)
    }

    /// The activations as half precision rows for the down products, into the shared region.
    fn put_activations(&mut self, dispatch: &Dispatch, act: &[f32]) -> Result<(), ModelError> {
        let halves = halves_of(dispatch, act, self.quantize_activations);
        self.client
            .put_at(self.client.layout.expert[3].offset, &halves)
            .map_err(fail)
    }

    /// The down products' results, with their scale shifts divided out.
    fn read_down(
        &self,
        chunks: &[Chunk],
        offsets: &[usize],
        shifts: &[Option<Vec<u8>>],
        e: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let refs: Vec<_> = shifts.iter().collect();
        self.read_results(chunks, offsets, e, &refs)
    }

    /// Gather the half precision rows of every entry's token into the shared region.
    fn put_gathered(&mut self, plan: &ExpertPlan, h2f: &[u16], e: usize) -> Result<(), ModelError> {
        let mut gathered = vec![0u16; plan.entry_token.len() * e];
        par::for_chunks(&mut gathered, e, |i, row| {
            let t = plan.entry_token[i];
            row.copy_from_slice(&h2f[t * e..(t + 1) * e]);
        });
        self.client
            .put_at(self.client.layout.expert[0].offset, &gathered)
            .map_err(fail)
    }

    /// One batch of products; the wait counts as NPU time.
    fn timed_products(&mut self, specs: &[Spec]) -> Result<Vec<Option<Vec<u8>>>, ModelError> {
        let started = Instant::now();
        let shifts = self.client.products(specs).map_err(fail)?;
        self.timings.npu += started.elapsed();
        Ok(shifts)
    }

    /// The gated activation of every entry from the gate and up results at the given offsets.
    fn activation(
        &self,
        ctx: &LayerCtx,
        plan: &ExpertPlan,
        (gate_at, up_at): (&[usize], &[usize]),
        shifts: &[Option<Vec<u8>>],
    ) -> Result<Vec<f32>, ModelError> {
        let (dispatch, view, ff) = (&ctx.dispatch, &ctx.view, ctx.c.n_ff);
        let gate_shifts: Vec<_> = shifts.iter().step_by(2).collect();
        let up_shifts: Vec<_> = shifts.iter().skip(1).step_by(2).collect();
        let mut gate = self.read_results(&plan.chunks, gate_at, ff, &gate_shifts)?;
        let mut up = self.read_results(&plan.chunks, up_at, ff, &up_shifts)?;
        add_expert_bias(&mut gate, ff, &plan.entry_expert, view.gate_b);
        add_expert_bias(&mut up, ff, &plan.entry_expert, view.up_b);
        let act = swiglu_rows(dispatch, &gate, &up, ff);
        Ok(act)
    }
}

/// The gated activation of `[entries][ff]` gate and up results, 16 entries per work item.
fn swiglu_rows(dispatch: &Dispatch, gate: &[f32], up: &[f32], ff: usize) -> Vec<f32> {
    let mut act = vec![0.0f32; gate.len()];
    let rows_per = 16;
    par::for_chunks(&mut act, ff * rows_per, |i, out| {
        let first = i * rows_per;
        let count = out.len() / ff;
        dispatch
            .swiglu_oai(
                &gate[first * ff..(first + count) * ff],
                &up[first * ff..(first + count) * ff],
                leleka_cpu_kernels::SwigluOaiParams {
                    alpha: SWIGLU_ALPHA,
                    limit: SWIGLU_LIMIT,
                },
                out,
            )
            .expect("activation kernel");
    });
    act
}

/// The gate and up products of every chunk, interleaved as the service expects them.
fn gate_up_specs(
    layout: &Layout,
    layer: usize,
    chunks: &[Chunk],
    (gate_at, up_at): (&[usize], &[usize]),
    (e, ff): (usize, usize),
) -> Vec<Spec> {
    let mut specs = Vec::with_capacity(chunks.len() * 2);
    for (c, ch) in chunks.iter().enumerate() {
        let input = layout.expert[0].offset + ch.start * e * 2;
        for (part, out) in [("ffn_gate_exps", gate_at[c]), ("ffn_up_exps", up_at[c])] {
            specs.push(Spec {
                name: format!("blk.{layer}.{part}.weight"),
                expert: Some(ch.ex),
                rows: ch.rows,
                cols: ff,
                input,
                out,
            });
        }
    }
    specs
}

/// The down product of every chunk, reading the activations gathered in the shared region.
fn down_specs(
    layout: &Layout,
    layer: usize,
    chunks: &[Chunk],
    down_at: &[usize],
    (e, ff): (usize, usize),
) -> Vec<Spec> {
    chunks
        .iter()
        .enumerate()
        .map(|(c, ch)| Spec {
            name: format!("blk.{layer}.ffn_down_exps.weight"),
            expert: Some(ch.ex),
            rows: ch.rows,
            cols: e,
            input: layout.expert[3].offset + ch.start * ff * 2,
            out: down_at[c],
        })
        .collect()
}

/// The weighted down results of each token's entries, plus the down bias, summed per token (`m * e`).
fn combine_down(plan: &ExpertPlan, view: &LayerView<'_>, down: &[f32], m: usize, e: usize) -> Vec<f32> {
    let mut moe = vec![0.0f32; m * e];
    par::for_chunks(&mut moe, e, |t, row| {
        for (idx, weight) in &plan.token_entries[t] {
            let ex = plan.entry_expert[*idx];
            let d = &down[idx * e..(idx + 1) * e];
            let bias = &view.down_b[ex * e..(ex + 1) * e];
            for ((m, d), b) in row.iter_mut().zip(d).zip(bias) {
                *m += weight * (d + b);
            }
        }
    });
    moe
}

impl NpuPrefill {
    /// The results of a batch laid out chunk after chunk at `offsets`, as one `[entries][width]` array of floats
    /// with the scale shifts (if any) divided out.
    pub(super) fn read_results(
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
            let halves = self.client.get_at(offsets[c], ch.rows * width).map_err(fail)?;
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
