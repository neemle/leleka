//! Uploading matrices and activations, planning MoE dispatch, and the plain matrix product.

use super::{
    BLOCK, Gpu, GpuActivations, GpuError, GpuMatrix, MXFP4_BYTES, MoePlan, Operands, ProductOutput, Q8_0_BYTES,
    Recorder, WeightKind, repack_activations, repack_mxfp4, repack_q8_0,
};

/// The blocks per row of a `rows` x `cols` matrix of `kind` stored in `len` bytes of ggml blocks.
fn matrix_blocks(kind: WeightKind, rows: usize, cols: usize, len: usize) -> Result<usize, GpuError> {
    let block_bytes = match kind {
        WeightKind::Q8_0 => Q8_0_BYTES,
        WeightKind::Mxfp4 => MXFP4_BYTES,
    };
    if cols == 0 || !cols.is_multiple_of(BLOCK) {
        return Err(GpuError::Shape(format!("{cols} columns is not a multiple of 32")));
    }
    let blocks = cols / BLOCK;
    if len != rows * blocks * block_bytes {
        return Err(GpuError::Shape(format!("{len} bytes for {rows} x {cols} {kind:?}")));
    }
    Ok(blocks)
}

/// The tokens routed to each expert, in choice order.
fn tokens_per_expert(chosen: &[u32], (used, experts): (usize, usize)) -> Vec<Vec<u32>> {
    let mut per_expert: Vec<Vec<u32>> = vec![Vec::new(); experts];
    for (i, expert) in chosen.iter().enumerate() {
        per_expert[*expert as usize].push((i / used) as u32);
    }
    per_expert
}

/// The expert tiles (expert, first compact row, rows, 0), the compact row to token map and each choice's
/// compact row, for choices grouped by expert in tiles of `rows_per_tile` rows.
fn group_entries(
    chosen: &[u32],
    (used, experts): (usize, usize),
    rows_per_tile: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let per_expert = tokens_per_expert(chosen, (used, experts));
    let mut rowmap = Vec::with_capacity(chosen.len());
    let mut tiles = Vec::new();
    let mut first = vec![0usize; experts];
    for (expert, list) in per_expert.iter().enumerate() {
        first[expert] = rowmap.len();
        for (c, chunk) in list.chunks(rows_per_tile).enumerate() {
            tiles.extend([
                expert as u32,
                (first[expert] + c * rows_per_tile) as u32,
                chunk.len() as u32,
                0,
            ]);
        }
        rowmap.extend_from_slice(list);
    }
    let mut next = first.clone();
    let mut entry_of = vec![0u32; chosen.len()];
    for (i, expert) in chosen.iter().enumerate() {
        entry_of[i] = next[*expert as usize] as u32;
        next[*expert as usize] += 1;
    }
    (tiles, rowmap, entry_of)
}

impl Gpu {
    // ---- weights and activations ----

    /// Upload `rows` rows of `cols` columns in ggml block layout.
    pub fn upload_matrix(
        &self,
        kind: WeightKind,
        rows: usize,
        cols: usize,
        ggml: &[u8],
    ) -> Result<GpuMatrix, GpuError> {
        let blocks = matrix_blocks(kind, rows, cols, ggml.len())?;
        let (quants, scales) = match kind {
            WeightKind::Q8_0 => repack_q8_0(ggml),
            WeightKind::Mxfp4 => repack_mxfp4(ggml),
        };
        let limit = u64::from(self.device.limits().max_storage_buffer_binding_size);
        let (q_bytes, s_bytes) = ((quants.len() * 4) as u64, (scales.len() * 4) as u64);
        if q_bytes > limit || s_bytes > limit {
            return Err(GpuError::Shape(format!(
                "matrix needs {q_bytes} bytes of quants but a binding holds {limit}"
            )));
        }
        Ok(GpuMatrix {
            kind,
            rows,
            blocks,
            quants: self.storage("weight quants", bytemuck::cast_slice(&quants)),
            scales: self.storage("weight scales", bytemuck::cast_slice(&scales)),
        })
    }

    /// Upload `m` rows of activations quantized to ggml Q8_0 blocks (`cols` per row).
    pub fn upload_activations(&self, m: usize, cols: usize, q8_0_blocks: &[u8]) -> Result<GpuActivations, GpuError> {
        if cols == 0 || !cols.is_multiple_of(BLOCK) || q8_0_blocks.len() != m * cols / BLOCK * Q8_0_BYTES {
            return Err(GpuError::Shape(format!(
                "{} bytes for {m} x {cols} Q8_0 activations",
                q8_0_blocks.len()
            )));
        }
        let (quants, scales) = repack_activations(q8_0_blocks);
        Ok(GpuActivations {
            m,
            blocks: cols / BLOCK,
            quants: self.storage("activation quants", bytemuck::cast_slice(&quants)),
            scales: self.storage("activation scales", bytemuck::cast_slice(&scales)),
        })
    }

    /// Empty activations for `m` rows of `cols` columns, to be filled by a kernel.
    pub fn new_activations(&self, m: usize, cols: usize) -> Result<GpuActivations, GpuError> {
        if m == 0 || cols == 0 || !cols.is_multiple_of(BLOCK) {
            return Err(GpuError::Shape(format!("{m} x {cols} activations")));
        }
        let blocks = cols / BLOCK;
        Ok(GpuActivations {
            m,
            blocks,
            quants: self.zeros(m * blocks * 8).buffer,
            scales: self.zeros(m * blocks).buffer,
        })
    }

    /// Group the router's choices (`chosen[t * used + slot]` = expert of token `t`'s `slot`) by expert for the
    /// grouped products.
    pub fn plan_moe(&self, chosen: &[u32], used: usize, experts: usize) -> Result<MoePlan, GpuError> {
        if used == 0 || !chosen.len().is_multiple_of(used) || chosen.iter().any(|e| *e as usize >= experts) {
            return Err(GpuError::Shape(format!(
                "{} choices for {used} slots and {experts} experts",
                chosen.len()
            )));
        }
        let tokens = chosen.len() / used;
        let rows_per_tile = 8 * self.moe_tile.0 as usize;
        let (tiles, rowmap, entry_of) = group_entries(chosen, (used, experts), rows_per_tile);
        Ok(MoePlan {
            tile_count: tiles.len() / 4,
            tiles: self.buf_u32(&tiles),
            rowmap: self.buf_u32(&rowmap),
            entry_of: self.buf_u32(&entry_of),
            entries: chosen.len(),
            experts,
            tokens,
            used,
        })
    }

    /// A recorder that batches kernel launches into one submission.
    pub fn recorder(&self) -> Recorder<'_> {
        Recorder {
            gpu: self,
            encoder: self.device.create_command_encoder(&Default::default()),
        }
    }

    /// `C[m][n] = A x W^T` for the activations `a` and weight rows `w`, read back as `m * n` floats.
    pub fn matmul(&self, w: &GpuMatrix, a: &GpuActivations) -> Result<Vec<f32>, GpuError> {
        if a.m == 0 || w.rows == 0 {
            return Ok(Vec::new());
        }
        let out = self.zeros(a.m * w.rows);
        let mut rec = self.recorder();
        rec.matmul(Operands { w, a }, ProductOutput { out: &out, bias: None }, false)?;
        rec.submit()?;
        self.read_f32(&out)
    }

    /// Run the product `iterations` times back to back on the GPU (no readback) and return the mean time
    /// per product in seconds, for benchmarks.
    pub fn time_matmul(&self, w: &GpuMatrix, a: &GpuActivations, iterations: usize) -> Result<f64, GpuError> {
        if iterations == 0 {
            return Err(GpuError::Shape("zero iterations".into()));
        }
        let out = self.zeros(a.m * w.rows);
        let run = |count: usize| -> Result<(), GpuError> {
            let mut rec = self.recorder();
            for _ in 0..count {
                rec.matmul(Operands { w, a }, ProductOutput { out: &out, bias: None }, false)?;
            }
            rec.submit()
        };
        run(1)?;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let start = std::time::Instant::now();
        run(iterations)?;
        Ok(start.elapsed().as_secs_f64() / iterations as f64)
    }
}
