//! Moved out of the parent module by STRA-338: impl Experimental (3).

#[allow(unused_imports)]
use super::*;



impl<'c> Experimental<'c> {

    // ------------------------------------------------------------------------------------ attention

    /// `qsa_decode_attn_batch` for the experimental KV modes: the chunk kernel of `pools`' mode, then the merge,
    /// under one drain. `scratch` holds `n_q * attn_scratch_floats(cap)` floats; the three partial buffers are
    /// carved from it exactly as the Original's wrapper does.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn attend(
        &self,
        p: &Paged,
        pools: &AttnPools<'_, '_>,
        q: &DeviceBuffer<'_>,
        table: &DeviceBuffer<'_>,
        ids: &DeviceBuffer<'_>,
        steps: &DeviceBuffer<'_>,
        cap: u64,
        n_q: u64,
        scratch: &mut DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::QsaAttn)?;
        let chunk_grid = experimental::attn_chunk_grid(cap, &p.shape, n_q)?;
        let merge_grid = experimental::attn_merge_grid(&p.shape, n_q)?;
        let n_chunks = chunk_grid[0] as u64;
        let n_head = p.shape.n_head() as u64;
        let stride = experimental::attn_scratch_floats(cap, &p.shape);
        let m_offset = n_chunks * n_head * attn::HD as u64 * 4;
        let l_offset = m_offset + n_chunks * n_head * 4;
        let q_bytes = n_q * n_head * attn::HD as u64 * 4;
        let (kv, ps) = (p.shape.kv_heads as i32, p.shape.page_size as i32);
        let table_bytes = p.table_entries * 4;
        let mut chunk = match pools {
            AttnPools::Q4 { k_q4, v_q4 } => self
                .call(ATTN_CHUNK_M2)
                .ro(q, q_bytes)?
                .ro(k_q4, p.shape.q4_bytes(p.pages))?
                .ro(v_q4, p.shape.q4_bytes(p.pages))?
                .ro(table, table_bytes)?
                .ro(ids, n_q * cap * 4)?
                .ro(steps, n_q * STEP_BYTES)?
                .i32(kv)
                .i32(ps),
            AttnPools::K8V4 { k_q, k_scale, v_q4 } => self
                .call(ATTN_CHUNK_M3)
                .ro(q, q_bytes)?
                .ro(k_q, p.shape.q8_code_bytes(p.pages))?
                .ro(k_scale, p.shape.q8_scale_bytes(p.pages))?
                .ro(v_q4, p.shape.q4_bytes(p.pages))?
                .ro(table, table_bytes)?
                .ro(ids, n_q * cap * 4)?
                .ro(steps, n_q * STEP_BYTES)?
                .i32(kv)
                .i32(ps),
            AttnPools::Keyless {
                v_q,
                v_scale,
                cos,
                sin,
                mrope,
            } => {
                let n_rot = leleka_experimental_ref::keyless::N_ROT as u64;
                let c = self
                    .call(ATTN_CHUNK_M4)
                    .ro(q, q_bytes)?
                    .ro(v_q, p.shape.q8_code_bytes(p.pages))?
                    .ro(v_scale, p.shape.q8_scale_bytes(p.pages))?
                    .ro(table, table_bytes)?
                    .ro(cos, 4)?
                    .ro(sin, 4)?;
                let c = match mrope {
                    Some(m) => c.ro(m, 4)?,
                    None => c.null(),
                };
                c.i32(n_rot as i32)
                    .ro(ids, n_q * cap * 4)?
                    .ro(steps, n_q * STEP_BYTES)?
                    .i32(kv)
                    .i32(ps)
            }
        };
        let scratch_bytes = n_q * stride * 4;
        chunk = chunk
            .rw_at(scratch, scratch_bytes, 0)?
            .rw_at(scratch, scratch_bytes, m_offset)?
            .rw_at(scratch, scratch_bytes, l_offset)?
            .i32(i32_of(n_chunks)?)
            .i32(i32_of(cap)?)
            .i64(i64_of(stride)?);
        let chunk = chunk.finish(chunk_grid)?;
        let merge = self
            .call(ATTN_MERGE)
            .ro_at(scratch, scratch_bytes, 0)?
            .ro_at(scratch, scratch_bytes, m_offset)?
            .ro_at(scratch, scratch_bytes, l_offset)?
            .i32(i32_of(n_chunks)?)
            .rw(out, q_bytes)?
            .i64(i64_of(stride)?)
            .finish(merge_grid)?;
        self.run(vec![chunk, merge])
    }
}
