//! The row sets one QSA index append works on: the host image before it, the host rows it appends, the device rows of
//! the arena path and the spans the index program writes. They replace long positional argument lists.

use super::ffi;

/// The host image of the index before a chunk: the pooled block keys, the tail and the spare (`dead`) rows.
#[derive(Clone, Copy)]
pub struct QsaIndexPrior<'a> {
    pub pooled: &'a [f32],
    pub tail: &'a [f32],
    pub dead: &'a [f32],
}

/// The host rows a chunk appends at `first_position`: the raw index scores, K, V, full Q and index query values of
/// `row_count` tokens. The position and the count travel with the rows because the lengths are checked against them.
#[derive(Clone, Copy)]
pub struct QsaChunkRows<'a> {
    pub first_position: u32,
    pub row_count: u32,
    pub raw_scores: &'a [f32],
    pub keys: &'a [f32],
    pub values: &'a [f32],
    pub full_query: &'a [f32],
    pub index_query: &'a [f32],
}

/// The device rows the arena index path reads: the first position, the row count and the spans of the raw index
/// scores, the full query and the index query that the projections already wrote.
#[derive(Clone, Copy)]
pub(crate) struct ArenaRows {
    pub(crate) first_position: u32,
    pub(crate) row_count: u32,
    pub(crate) raw_scores: ffi::BufferHandle,
    pub(crate) full_query: ffi::BufferHandle,
    pub(crate) index_query: ffi::BufferHandle,
}

/// The spans the index program touches besides its input rows: the four norm weights it reads and the five outputs
/// (K, V, Q, selected IDs, steps) it writes.
#[derive(Clone, Copy)]
pub(crate) struct IndexProgramSpans {
    pub(crate) norm_weights: [ffi::BufferHandle; 4],
    pub(crate) outputs: [ffi::BufferHandle; 5],
}

/// One index append as the select path runs it: the image before it, the rows it appends and whether it is the T1
/// decode step (one row, scalar append and FP32 warp scores).
#[derive(Clone, Copy)]
pub(super) struct SelectRequest<'a> {
    pub(super) prior: QsaIndexPrior<'a>,
    pub(super) rows: QsaChunkRows<'a>,
    pub(super) is_decode: bool,
}

impl<'a> SelectRequest<'a> {
    /// The prior image and the row values in the order the length and finiteness checks walk them.
    pub(super) fn inputs(&self) -> [&'a [f32]; 8] {
        let (prior, rows) = (self.prior, self.rows);
        [
            prior.pooled,
            prior.tail,
            prior.dead,
            rows.raw_scores,
            rows.keys,
            rows.values,
            rows.full_query,
            rows.index_query,
        ]
    }
}
