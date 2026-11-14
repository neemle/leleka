//! Running matrix-vector jobs across the pool and quantizing activations.

use super::{
    Act, Arc, BLOCK, Chunk, ChunkCounter, ChunkResults, Dispatch, Kind, MIN_CHUNK_ROWS, MULTI_MAX, MatvecJob, Model,
    ModelError, Q8_0_BYTES, Q8rRef, fmt, half_to_f32,
};

/// A region under way: the jobs, their row chunks and the counter the participants claim chunks from.
struct Region {
    jobs: Arc<Vec<MatvecJob>>,
    chunks: Arc<Vec<Chunk>>,
    counter: Arc<ChunkCounter>,
    dispatch: Dispatch,
    multi: bool,
}

fn kernel_error(e: impl fmt::Display) -> ModelError {
    ModelError::Invalid(format!("kernel: {e}"))
}

/// The activations of a job as the multi-activation kernels read them.
fn multi_refs(job: &MatvecJob) -> Vec<Q8rRef<'_>> {
    job.acts
        .iter()
        .map(|a| Q8rRef {
            scales: &a.scales,
            quants: &a.quants,
        })
        .collect()
}

impl Region {
    /// One participant: claim chunks until none is left.
    fn run(&self) -> ChunkResults {
        let mut done = Vec::new();
        while let Some(ci) = self.counter.claim() {
            done.push((ci, self.compute_chunk(ci)?));
        }
        Ok(done)
    }

    /// The products of one chunk of rows against every activation of its job, `[row][activation]`.
    fn compute_chunk(&self, ci: usize) -> Result<Vec<f32>, ModelError> {
        let chunk = &self.chunks[ci];
        let job = &self.jobs[chunk.job];
        let data = job.matrix.data();
        let row_bytes = job.matrix.row_bytes();
        let width = job.acts.len();
        // with several activations the row is decoded once for up to MULTI_MAX of them; every
        // value is bit for bit the one-activation kernel's
        let refs = if self.multi && width > 1 {
            multi_refs(job)
        } else {
            Vec::new()
        };
        let mut out = vec![0.0f32; chunk.rows * width];
        for (r, values) in out.chunks_exact_mut(width).enumerate() {
            let row_index = job.first_row + chunk.start + r;
            let row = &data[row_index * row_bytes..(row_index + 1) * row_bytes];
            let bias = job.bias.as_ref().map_or(0.0, |b| b.data[b.offset + chunk.start + r]);
            self.row_products(job, row, &refs, values)?;
            for v in values.iter_mut() {
                *v += bias;
            }
        }
        Ok(out)
    }

    /// One weight row against every activation of its job.
    fn row_products(&self, job: &MatvecJob, row: &[u8], refs: &[Q8rRef], values: &mut [f32]) -> Result<(), ModelError> {
        let dispatch = self.dispatch;
        if values.len() == 1 || !self.multi {
            for (act, slot) in job.acts.iter().zip(values.iter_mut()) {
                *slot = match job.matrix.kind {
                    Kind::Q8_0 => dispatch.dot_q8_0_q8_0(row, &act.blocks),
                    Kind::Mxfp4 => dispatch.dot_mxfp4_q8r(row, &act.scales, &act.quants),
                }
                .map_err(kernel_error)?;
            }
        } else {
            for (group, slots) in refs.chunks(MULTI_MAX).zip(values.chunks_mut(MULTI_MAX)) {
                match job.matrix.kind {
                    Kind::Q8_0 => dispatch.dot_q8_0_q8r_multi(row, group, slots),
                    Kind::Mxfp4 => dispatch.dot_mxfp4_q8r_multi(row, group, slots),
                }
                .map_err(kernel_error)?;
            }
        }
        Ok(())
    }
}

/// Cut every job into contiguous row chunks of about `chunk_rows` rows.
fn cut_chunks(jobs: &[MatvecJob], chunk_rows: usize) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    for (ji, job) in jobs.iter().enumerate() {
        let mut start = 0;
        while start < job.rows {
            let rows = chunk_rows.min(job.rows - start);
            chunks.push(Chunk { job: ji, start, rows });
            start += rows;
        }
    }
    chunks
}

impl Model {
    /// Run a group of products as ONE parallel region. Participants claim row chunks from a shared
    /// counter, so the region ends when the slowest chunk ends rather than the slowest thread's share.
    /// Each weight row is read once and used against every activation of its job.
    pub(super) fn run_region(&self, jobs: Vec<MatvecJob>) -> Result<Vec<Vec<f32>>, ModelError> {
        let total: usize = jobs.iter().map(|j| j.rows).sum();
        let target_chunks = (self.pool.participants() * 6).max(1);
        let chunk_rows = (total / target_chunks).max(MIN_CHUNK_ROWS);
        let chunks = Arc::new(cut_chunks(&jobs, chunk_rows));
        let jobs = Arc::new(jobs);
        let region = Region {
            jobs: jobs.clone(),
            chunks: chunks.clone(),
            counter: ChunkCounter::new(chunks.len()),
            dispatch: self.dispatch,
            multi: self.multi_activation,
        };
        let parts: Vec<ChunkResults> = self.pool.broadcast(move |_| region.run());
        let mut outputs: Vec<Vec<f32>> = jobs.iter().map(|j| vec![0.0; j.rows * j.acts.len()]).collect();
        for part in parts {
            for (ci, values) in part? {
                let chunk = &chunks[ci];
                let width = jobs[chunk.job].acts.len();
                outputs[chunk.job][chunk.start * width..(chunk.start + chunk.rows) * width].copy_from_slice(&values);
            }
        }
        Ok(outputs)
    }

    pub(super) fn quantize(&self, x: &[f32]) -> Result<Arc<Act>, ModelError> {
        let mut blocks = vec![0u8; x.len() / BLOCK * Q8_0_BYTES];
        self.dispatch
            .quantize_q8_0(x, &mut blocks)
            .map_err(|e| ModelError::Invalid(format!("quantize: {e}")))?;
        let mut scales = Vec::with_capacity(x.len() / BLOCK);
        let mut quants = Vec::with_capacity(x.len());
        for block in blocks.as_chunks::<Q8_0_BYTES>().0 {
            scales.push(half_to_f32(u16::from_le_bytes([block[0], block[1]])));
            quants.extend(block[2..].iter().map(|q| *q as i8));
        }
        Ok(Arc::new(Act { blocks, scales, quants }))
    }
}
