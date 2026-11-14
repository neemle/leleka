//! The domain groups of the public `Experimental` launches (K/V pairs, page-table and step records, gather indexes,
//! streaming geometry, control-vector and attention operands), so that no facade call takes more than five parameters.

use super::{AttnPools, DeviceBuffer, KvShape, Paged, StreamFormat};

/// The K and V counterparts of one kind of operand (pools, current rows, scratch arrays).
pub struct KvPair<T> {
    pub keys: T,
    pub values: T,
}

/// The page table and the device step record (position and page table of the cell) of a step append.
pub struct PageStep<'a, 'b> {
    pub table: &'a DeviceBuffer<'b>,
    pub step: &'a DeviceBuffer<'b>,
}

/// The index buffers of a Q4_0 / INT8 gather: page table, selected cell ids (at most `max_ids`), step record.
pub struct GatherIndex<'a, 'b> {
    pub table: &'a DeviceBuffer<'b>,
    pub ids: &'a DeviceBuffer<'b>,
    pub step: &'a DeviceBuffer<'b>,
    pub max_ids: u64,
}

/// The `tokens` cells of a prefill append starting at position `first_position`; K and V rows are
/// `[token][kv_head][head_dim]`.
pub struct BatchRows<'a, 'b> {
    pub first_position: i64,
    pub tokens: u64,
    pub keys: &'a DeviceBuffer<'b>,
    pub values: &'a DeviceBuffer<'b>,
}

/// The read side of one INT8 pool: the codes and their scales.
pub struct Q8Pool<'a, 'b> {
    pub codes: &'a DeviceBuffer<'b>,
    pub scales: &'a DeviceBuffer<'b>,
}

/// The write side of one INT8 pool in a step append: the codes, their scales and the current cell row to quantize.
pub struct Q8PoolAppend<'a, 'b> {
    pub codes: &'a mut DeviceBuffer<'b>,
    pub scales: &'a mut DeviceBuffer<'b>,
    pub current_row: &'a DeviceBuffer<'b>,
}

/// The block and slot counts of a streamed layer's residency map.
#[derive(Clone, Copy)]
pub struct StreamDims {
    pub n_blocks: u64,
    pub n_slots: u64,
}

/// The extent of one `kv_stream_resolve`: the map dimensions plus the query count and the per-query id capacity.
#[derive(Clone, Copy)]
pub struct ResolveDims {
    pub stream: StreamDims,
    pub n_q: u64,
    pub cap: u64,
}

/// What a `stream_resolve` resolves: the streamed format, the pool shape and the extent of the call.
#[derive(Clone, Copy)]
pub struct ResolveGeometry<'a> {
    pub format: StreamFormat,
    pub shape: &'a KvShape,
    pub dims: ResolveDims,
}

/// The device block ids a `stream_resolve` maps to slots and the step records of its queries.
pub struct ResolveIndex<'a, 'b> {
    pub ids: &'a DeviceBuffer<'b>,
    pub steps: &'a DeviceBuffer<'b>,
}

/// The host-tier arrays a `stream_resolve` copies missed blocks from and the slot arrays it copies them into, in the
/// order of `stream_runs`.
pub struct StreamArrays<'a, 'm, 'b> {
    pub host: &'a [&'m DeviceBuffer<'b>],
    pub slots: &'a mut [&'m mut DeviceBuffer<'b>],
}

/// The geometry of one `cvec_apply`: `tokens` residual rows of `hc` streams of `n_embd`, at row stride `r_ld`.
pub struct CvecDims {
    pub n_embd: u64,
    pub hc: u64,
    pub tokens: u64,
    pub layer: u64,
    pub n_layers: u64,
    pub r_ld: u64,
}

/// A control vector as `cvec_apply` reads it: the direction, the per-layer scales, the on-flag and how it is applied.
pub struct ControlVector<'a, 'b> {
    pub direction: &'a DeviceBuffer<'b>,
    pub layer_scales: &'a DeviceBuffer<'b>,
    pub on_flag: &'a DeviceBuffer<'b>,
    pub mode: leleka_experimental_ref::cvec::CvecMode,
}

/// The paged KV an attention call reads: its geometry, the pool arrays of its mode and the page table.
pub struct AttendKv<'a, 'b> {
    pub paged: &'a Paged,
    pub pools: &'a AttnPools<'a, 'b>,
    pub table: &'a DeviceBuffer<'b>,
}

/// The queries of an attention call: the query rows and how many queries they hold.
pub struct QueryBatch<'a, 'b> {
    pub rows: &'a DeviceBuffer<'b>,
    pub count: u64,
}

/// The cells each query attends: up to `cap` ids per query and the step records of the queries.
pub struct CellSelection<'a, 'b> {
    pub ids: &'a DeviceBuffer<'b>,
    pub steps: &'a DeviceBuffer<'b>,
    pub cap: u64,
}

/// Where an attention call writes: the scratch that holds the chunk partials and the output rows.
pub struct AttendDestination<'a, 'b> {
    pub scratch: &'a mut DeviceBuffer<'b>,
    pub out: &'a mut DeviceBuffer<'b>,
}
