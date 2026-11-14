//! The operands of the Q4 batch append, the Q4 gather and the INT8 step append, bundled so that each launch chain
//! lives in a method of its own.

use super::{Call, DeviceBuffer, Experimental, Launch, Paged, Q4_APPEND_BATCH, Q4_GATHER_STEP, Result, STEP_BYTES};

/// The operands of one `kv_append_q4` (prefill) launch pair; `launch` builds the K (`is_v` 0) or V (`is_v` 1) pass.
pub(super) struct Q4Batch<'a, 'b> {
    pub(super) p: &'a Paged,
    pub(super) k_q4: &'a DeviceBuffer<'b>,
    pub(super) v_q4: &'a DeviceBuffer<'b>,
    pub(super) table: &'a DeviceBuffer<'b>,
    pub(super) k: &'a DeviceBuffer<'b>,
    pub(super) v: &'a DeviceBuffer<'b>,
    pub(super) pos0: i64,
    pub(super) rows: u64,
    pub(super) grid: [u32; 3],
}

impl Q4Batch<'_, '_> {
    pub(super) fn launch(&self, gpu: &Experimental<'_>, is_v: i32) -> Result<Launch> {
        let (q4, table_bytes) = (self.p.shape.q4_bytes(self.p.pages), self.p.table_entries * 4);
        let call = gpu.call(Q4_APPEND_BATCH).rw(self.k_q4, q4)?.rw(self.v_q4, q4)?.ro(self.table, table_bytes)?;
        let call = call.i64(self.pos0).ro(self.k, self.rows)?.ro(self.v, self.rows)?;
        call.shape_scalars(&self.p.shape).i32(is_v).nulls(4).finish(self.grid)
    }
}

/// The operands of one `kv_gather_q4_step` launch.
pub(super) struct Q4Gather<'a, 'b> {
    pub(super) p: &'a Paged,
    pub(super) k_q4: &'a DeviceBuffer<'b>,
    pub(super) v_q4: &'a DeviceBuffer<'b>,
    pub(super) table: &'a DeviceBuffer<'b>,
    pub(super) ids: &'a DeviceBuffer<'b>,
    pub(super) step: &'a DeviceBuffer<'b>,
    pub(super) max_ids: u64,
    pub(super) k_scratch: &'a DeviceBuffer<'b>,
    pub(super) v_scratch: &'a DeviceBuffer<'b>,
}

impl Q4Gather<'_, '_> {
    pub(super) fn launch(&self, gpu: &Experimental<'_>, grid: [u32; 3]) -> Result<Launch> {
        let p = self.p;
        let q4 = p.shape.q4_bytes(p.pages);
        let scratch = p.shape.gather_scratch_bytes(self.max_ids);
        let reads = gpu
            .call(Q4_GATHER_STEP)
            .ro(self.k_q4, q4)?
            .ro(self.v_q4, q4)?
            .ro(self.table, p.table_entries * 4)?
            .ro(self.ids, self.max_ids * 4)?
            .ro(self.step, STEP_BYTES)?;
        reads.shape_scalars(&p.shape).rw(self.k_scratch, scratch)?.rw(self.v_scratch, scratch)?.finish(grid)
    }
}

/// The operands of one `kv_append_q8_step` launch that the keyed and the keyless (V-only) forms share.
pub(super) struct Q8Step<'a, 'b> {
    pub(super) p: &'a Paged,
    pub(super) v_q: &'a DeviceBuffer<'b>,
    pub(super) v_scale: &'a DeviceBuffer<'b>,
    pub(super) table: &'a DeviceBuffer<'b>,
    pub(super) step: &'a DeviceBuffer<'b>,
}

impl Q8Step<'_, '_> {
    /// Bytes of one cell's current K or V row.
    pub(super) fn cell(&self) -> u64 {
        self.p.shape.kv_heads as u64 * self.p.shape.head_dim as u64 * 4
    }

    fn sizes(&self) -> (u64, u64) {
        (self.p.shape.q8_code_bytes(self.p.pages), self.p.shape.q8_scale_bytes(self.p.pages))
    }

    /// The pointer arguments of a cache with K codes, scales and the K input.
    pub(super) fn keyed<'g, 'c>(
        &self,
        c: Call<'g, 'c>,
        k_q: &DeviceBuffer<'_>,
        k_scale: &DeviceBuffer<'_>,
        kcur: &DeviceBuffer<'_>,
    ) -> Result<Call<'g, 'c>> {
        let (codes, scales) = self.sizes();
        let mut c = c.rw(k_q, codes)?.rw(self.v_q, codes)?.rw(k_scale, scales)?;
        c = c.rw(self.v_scale, scales)?.ro(self.table, self.p.table_entries * 4)?.ro(self.step, STEP_BYTES)?;
        c = c.ro(kcur, self.cell())?;
        Ok(c)
    }

    /// The pointer arguments of a V-only cache: no K codes, scales or K input.
    pub(super) fn keyless<'g, 'c>(&self, c: Call<'g, 'c>) -> Result<Call<'g, 'c>> {
        let (codes, scales) = self.sizes();
        let mut c = c.null().rw(self.v_q, codes)?.null().rw(self.v_scale, scales)?;
        c = c.ro(self.table, self.p.table_entries * 4)?.ro(self.step, STEP_BYTES)?.null();
        Ok(c)
    }
}
