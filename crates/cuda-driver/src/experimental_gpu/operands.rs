//! The operand bundles of the public `Experimental` launches: buffers and geometry that travel together, grouped by
//! meaning so that no facade call takes more than five parameters (lawbook 301).

#[allow(unused_imports)]
use super::*;

/// The K and V counterparts of one kind of operand (pools, current rows, scratch arrays).
pub struct KvPair<T> {
    pub k: T,
    pub v: T,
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

/// The `tokens` cells of a prefill append starting at position `pos0`; K and V are `[token][kv_head][head_dim]`.
pub struct BatchRows<'a, 'b> {
    pub pos0: i64,
    pub tokens: u64,
    pub k: &'a DeviceBuffer<'b>,
    pub v: &'a DeviceBuffer<'b>,
}

/// The read side of one INT8 pool: the codes and their scales.
pub struct Q8Stream<'a, 'b> {
    pub q: &'a DeviceBuffer<'b>,
    pub scale: &'a DeviceBuffer<'b>,
}

/// The write side of one INT8 pool in a step append: the codes, their scales and the current cell row.
pub struct Q8Append<'a, 'b> {
    pub q: &'a mut DeviceBuffer<'b>,
    pub scale: &'a mut DeviceBuffer<'b>,
    pub cur: &'a DeviceBuffer<'b>,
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

/// The buffers of a `stream_resolve`: the block ids and step records, then the host-tier and slot arrays in the
/// order of `stream_runs`.
pub struct ResolveBuffers<'a, 'm, 'b> {
    pub ids: &'a DeviceBuffer<'b>,
    pub steps: &'a DeviceBuffer<'b>,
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

/// The device buffers of one `cvec_apply`: the residual (rewritten in place), the direction, the layer scales and
/// the on-flag.
pub struct CvecOperands<'a, 'b> {
    pub r: &'a mut DeviceBuffer<'b>,
    pub dir: &'a DeviceBuffer<'b>,
    pub s_l: &'a DeviceBuffer<'b>,
    pub on: &'a DeviceBuffer<'b>,
}

/// The read side of one `attend`: the queries, the page table and id/step indexes, and the per-query id capacity.
pub struct AttendInputs<'a, 'b> {
    pub q: &'a DeviceBuffer<'b>,
    pub table: &'a DeviceBuffer<'b>,
    pub ids: &'a DeviceBuffer<'b>,
    pub steps: &'a DeviceBuffer<'b>,
    pub cap: u64,
    pub n_q: u64,
}

/// The write side of one `attend`: the partial-result scratch and the attention output.
pub struct AttendOutput<'a, 'b> {
    pub scratch: &'a mut DeviceBuffer<'b>,
    pub out: &'a mut DeviceBuffer<'b>,
}
