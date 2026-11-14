//! The inputs and derived sizes shared by the chunk and merge launches of `Experimental::attend`.

use super::{
    ATTN_CHUNK_M2, ATTN_CHUNK_M3, ATTN_CHUNK_M4, ATTN_MERGE, AttnPools, Call, DeviceBuffer, Experimental, Paged,
    Result, STEP_BYTES, attn, experimental, i32_of, i64_of,
};

/// The inputs and the derived sizes of one `attend`.
pub(super) struct Attend<'a, 'b> {
    pub(super) p: &'a Paged,
    pub(super) q: &'a DeviceBuffer<'b>,
    pub(super) table: &'a DeviceBuffer<'b>,
    pub(super) ids: &'a DeviceBuffer<'b>,
    pub(super) steps: &'a DeviceBuffer<'b>,
    pub(super) cap: u64,
    pub(super) n_q: u64,
    pub(super) n_chunks: u64,
}

impl Attend<'_, '_> {
    fn n_head(&self) -> u64 {
        self.p.shape.n_head() as u64
    }
    fn stride(&self) -> u64 {
        experimental::attn_scratch_floats(self.cap, &self.p.shape)
    }
    fn m_offset(&self) -> u64 {
        self.n_chunks * self.n_head() * attn::HD as u64 * 4
    }
    fn l_offset(&self) -> u64 {
        self.m_offset() + self.n_chunks * self.n_head() * 4
    }
    fn q_bytes(&self) -> u64 {
        self.n_q * self.n_head() * attn::HD as u64 * 4
    }
    fn scratch_bytes(&self) -> u64 {
        self.n_q * self.stride() * 4
    }
    fn table_bytes(&self) -> u64 {
        self.p.table_entries * 4
    }

    /// The chunk kernel of `pools`' mode with its pool, table, id and step pointers and page scalars.
    pub(super) fn chunk<'g, 'c>(&self, gpu: &'g Experimental<'c>, pools: &AttnPools<'_, '_>) -> Result<Call<'g, 'c>> {
        match pools {
            AttnPools::Q4 { k_q4, v_q4 } => self.q4_chunk(gpu, k_q4, v_q4),
            AttnPools::K8V4 { k_q, k_scale, v_q4 } => self.k8v4_chunk(gpu, k_q, k_scale, v_q4),
            AttnPools::Keyless { v_q, v_scale, cos, sin, mrope } => {
                self.keyless_chunk(gpu, [v_q, v_scale, cos, sin], *mrope)
            }
        }
    }

    /// `ids`, `steps` and the page scalars that close the leading arguments of every chunk kernel.
    fn ids_steps<'g, 'c>(&self, c: Call<'g, 'c>) -> Result<Call<'g, 'c>> {
        Ok(c.ro(self.ids, self.n_q * self.cap * 4)?
            .ro(self.steps, self.n_q * STEP_BYTES)?
            .i32(self.p.shape.kv_heads as i32)
            .i32(self.p.shape.page_size as i32))
    }

    /// Mode 2: Q4_0 keys and values.
    fn q4_chunk<'g, 'c>(
        &self,
        gpu: &'g Experimental<'c>,
        k_q4: &DeviceBuffer<'_>,
        v_q4: &DeviceBuffer<'_>,
    ) -> Result<Call<'g, 'c>> {
        let p = self.p;
        let c = gpu
            .call(ATTN_CHUNK_M2)
            .ro(self.q, self.q_bytes())?
            .ro(k_q4, p.shape.q4_bytes(p.pages))?
            .ro(v_q4, p.shape.q4_bytes(p.pages))?
            .ro(self.table, self.table_bytes())?;
        self.ids_steps(c)
    }

    /// Mode 3: INT8 keys with their scales, Q4_0 values.
    fn k8v4_chunk<'g, 'c>(
        &self,
        gpu: &'g Experimental<'c>,
        k_q: &DeviceBuffer<'_>,
        k_scale: &DeviceBuffer<'_>,
        v_q4: &DeviceBuffer<'_>,
    ) -> Result<Call<'g, 'c>> {
        let p = self.p;
        let c = gpu
            .call(ATTN_CHUNK_M3)
            .ro(self.q, self.q_bytes())?
            .ro(k_q, p.shape.q8_code_bytes(p.pages))?
            .ro(k_scale, p.shape.q8_scale_bytes(p.pages))?
            .ro(v_q4, p.shape.q4_bytes(p.pages))?
            .ro(self.table, self.table_bytes())?;
        self.ids_steps(c)
    }

    /// Mode 4: V-only INT8 (`[v_q, v_scale, cos, sin]`), keys rebuilt by RoPE, optional M-RoPE positions.
    fn keyless_chunk<'g, 'c>(
        &self,
        gpu: &'g Experimental<'c>,
        [v_q, v_scale, cos, sin]: [&DeviceBuffer<'_>; 4],
        mrope: Option<&DeviceBuffer<'_>>,
    ) -> Result<Call<'g, 'c>> {
        let p = self.p;
        let n_rot = leleka_experimental_ref::keyless::N_ROT as u64;
        let c = gpu
            .call(ATTN_CHUNK_M4)
            .ro(self.q, self.q_bytes())?
            .ro(v_q, p.shape.q8_code_bytes(p.pages))?
            .ro(v_scale, p.shape.q8_scale_bytes(p.pages))?
            .ro(self.table, self.table_bytes())?
            .ro(cos, 4)?
            .ro(sin, 4)?;
        let c = match mrope {
            Some(m) => c.ro(m, 4)?,
            None => c.null(),
        };
        self.ids_steps(c.i32(n_rot as i32))
    }

    /// The three scratch carve-outs the chunk kernel writes (partials, running max, running sum) and its scalars.
    pub(super) fn chunk_scratch<'g, 'c>(&self, c: Call<'g, 'c>, scratch: &DeviceBuffer<'_>) -> Result<Call<'g, 'c>> {
        let bytes = self.scratch_bytes();
        Ok(c.rw_at(scratch, bytes, 0)?
            .rw_at(scratch, bytes, self.m_offset())?
            .rw_at(scratch, bytes, self.l_offset())?
            .i32(i32_of(self.n_chunks)?)
            .i32(i32_of(self.cap)?)
            .i64(i64_of(self.stride())?))
    }

    /// The merge kernel: reads the same three carve-outs back and writes `out`.
    pub(super) fn merge<'g, 'c>(
        &self,
        gpu: &'g Experimental<'c>,
        scratch: &DeviceBuffer<'_>,
        out: &DeviceBuffer<'_>,
    ) -> Result<Call<'g, 'c>> {
        let bytes = self.scratch_bytes();
        Ok(gpu
            .call(ATTN_MERGE)
            .ro_at(scratch, bytes, 0)?
            .ro_at(scratch, bytes, self.m_offset())?
            .ro_at(scratch, bytes, self.l_offset())?
            .i32(i32_of(self.n_chunks)?)
            .rw(out, self.q_bytes())?
            .i64(i64_of(self.stride())?))
    }
}
