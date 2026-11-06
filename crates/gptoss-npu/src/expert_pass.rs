//! The expert products of one layer through the service and reading their results.

#[allow(unused_imports)]
use super::*;

impl NpuPrefill {
    /// All experts of one batch at once. The entries (token, expert pairs) are sorted by expert and gathered into
    /// one array in the shared region; the gate and up products of every expert go to the service as one batch,
    /// the activation runs on all cores, then the down products go as another batch. Because the service sees the
    /// whole list it prepares each product's weights while the device runs the one before it. Returns the
    /// weighted expert outputs per token (`m * e`).
    #[allow(clippy::too_many_arguments)] // the pieces of one layer step, passed explicitly
    pub(super) fn experts(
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
        self.client.put_at(layout.expert[0].offset, &gathered).map_err(fail)?;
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
        self.client.put_at(layout.expert[3].offset, &halves).map_err(fail)?;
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
