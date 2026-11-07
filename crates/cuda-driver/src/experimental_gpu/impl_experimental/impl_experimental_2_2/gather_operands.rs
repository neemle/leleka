//! The operands of the INT8 gather and the geometry of the KV-stream resolve, bundled so that each launch chain lives
//! in a method of its own.

#[allow(unused_imports)]
use super::*;

/// The operands of one `kv_gather_q8_step` launch.
pub(super) struct Q8Gather<'a, 'b> {
    pub(super) p: &'a Paged,
    pub(super) k_q: &'a DeviceBuffer<'b>,
    pub(super) v_q: &'a DeviceBuffer<'b>,
    pub(super) k_scale: &'a DeviceBuffer<'b>,
    pub(super) v_scale: &'a DeviceBuffer<'b>,
    pub(super) table: &'a DeviceBuffer<'b>,
    pub(super) ids: &'a DeviceBuffer<'b>,
    pub(super) step: &'a DeviceBuffer<'b>,
    pub(super) max_ids: u64,
    pub(super) k_scratch: &'a DeviceBuffer<'b>,
    pub(super) v_scratch: &'a DeviceBuffer<'b>,
}

impl Q8Gather<'_, '_> {
    /// The read-only pointer arguments: the codes and scales, then the table, the ids and the step record.
    fn reads<'g, 'c>(&self, gpu: &'g Experimental<'c>) -> Result<Call<'g, 'c>> {
        let p = self.p;
        let (codes, scales) = (p.shape.q8_code_bytes(p.pages), p.shape.q8_scale_bytes(p.pages));
        let reads = gpu
            .call(Q8_GATHER_STEP)
            .ro(self.k_q, codes)?
            .ro(self.v_q, codes)?
            .ro(self.k_scale, scales)?
            .ro(self.v_scale, scales)?;
        reads.ro(self.table, p.table_entries * 4)?.ro(self.ids, self.max_ids * 4)?.ro(self.step, STEP_BYTES)
    }

    pub(super) fn launch(&self, gpu: &Experimental<'_>, grid: [u32; 3]) -> Result<Launch> {
        let scratch = self.p.shape.gather_scratch_bytes(self.max_ids);
        let reads = self.reads(gpu)?;
        reads.shape_scalars(&self.p.shape).rw(self.k_scratch, scratch)?.rw(self.v_scratch, scratch)?.finish(grid)
    }
}

/// The block and slot counts of a streamed layer's residency map.
#[derive(Clone, Copy)]
pub(super) struct StreamDims {
    pub(super) n_blocks: u64,
    pub(super) n_slots: u64,
}

/// The extent of one `kv_stream_resolve`: the map dimensions plus the query count and the per-query id capacity.
#[derive(Clone, Copy)]
pub(super) struct ResolveDims {
    pub(super) stream: StreamDims,
    pub(super) n_q: u64,
    pub(super) cap: u64,
}

impl<'c> Experimental<'c> {
    /// The `kv_stream_resolve` launch of `stream_resolve`: the map, the block ids, the step records, the scalars.
    pub(super) fn resolve_launch(
        &self,
        map: &StreamMap<'_, '_>,
        shape: &KvShape,
        ids: &DeviceBuffer<'_>,
        steps: &DeviceBuffer<'_>,
        dims: ResolveDims,
    ) -> Result<Launch> {
        let ResolveDims { stream: StreamDims { n_blocks, n_slots }, n_q, cap } = dims;
        let call = map.bind(self.call(STREAM_RESOLVE), n_blocks, n_slots, true)?;
        let call = call.i64(i64_of(n_slots)?).ro(ids, n_q * cap * 4)?.ro(steps, n_q * STEP_BYTES)?;
        let resolve = call.i32(i32_of(n_q)?).i32(i32_of(cap)?).i32(shape.page_size as i32);
        resolve.finish(experimental::STREAM_RESOLVE_GRID)
    }
}
