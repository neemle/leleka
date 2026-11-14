//! The activation, matvec job and chunk types of the parallel regions.

use super::{Arc, Bias, ModelError, QMatrix};

/// A quantized activation row in both layouts the kernels use: ggml Q8_0 blocks (for Q8_0 weights) and
/// the "q8r" layout, f32 scales converted once plus contiguous int8 quants (for the MXFP4 experts).
pub(super) struct Act {
    pub(super) blocks: Vec<u8>,
    pub(super) scales: Vec<f32>,
    pub(super) quants: Vec<i8>,
}

/// One product inside a region: `rows` rows starting at `first_row` of `matrix`, each against every
/// quantized activation in `acts` (one for a decoded token, one per token for a prefill chunk), plus an
/// optional bias slice. The output is laid out `[row][activation]`.
pub(super) struct MatvecJob {
    pub(super) matrix: QMatrix,
    pub(super) first_row: usize,
    pub(super) rows: usize,
    pub(super) acts: Vec<Arc<Act>>,
    pub(super) bias: Option<Bias>,
}

/// A contiguous range of rows of one job, claimed by one participant at a time.
pub(super) struct Chunk {
    pub(super) job: usize,
    pub(super) start: usize,
    pub(super) rows: usize,
}

pub(super) type ChunkResults = Result<Vec<(usize, Vec<f32>)>, ModelError>;

/// What one participant of the attention region returns: `(token, KV head, outputs of its query heads)`.
pub(super) type AttentionParts = Result<Vec<(usize, usize, Vec<f32>)>, ModelError>;
