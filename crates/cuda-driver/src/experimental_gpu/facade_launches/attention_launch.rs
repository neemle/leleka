//! The attention launch of the experimental KV modes: the chunk kernel of the pool mode, then the merge.

use super::{
    ATTN_CHUNK_M2, ATTN_CHUNK_M3, ATTN_CHUNK_M4, ATTN_MERGE, AttendDestination, AttendKv, AttnPools, Call,
    CellSelection, DeviceBuffer, Experimental, Paged, Program, QueryBatch, Result, STEP_BYTES, attn, experimental,
    i32_of, i64_of,
};

mod attend_inputs;
use attend_inputs::Attend;

impl<'c> Experimental<'c> {
    // ------------------------------------------------------------------------------------ attention

    /// `qsa_decode_attn_batch` for the experimental KV modes: the chunk kernel of `pools`' mode, then the merge,
    /// under one drain. `scratch` holds `n_q * attn_scratch_floats(cap)` floats; the three partial buffers are
    /// carved from it exactly as the Original's wrapper does.
    pub fn attend(
        &self,
        kv: AttendKv<'_, '_>,
        queries: QueryBatch<'_, '_>,
        cells: CellSelection<'_, '_>,
        destination: AttendDestination<'_, '_>,
    ) -> Result<()> {
        let AttendKv { paged: p, pools, table } = kv;
        let QueryBatch { rows: q, count: n_q } = queries;
        let CellSelection { ids, steps, cap } = cells;
        let AttendDestination { scratch, out } = destination;
        self.expect(Program::QsaAttn)?;
        let chunk_grid = experimental::attn_chunk_grid(cap, &p.shape, n_q)?;
        let merge_grid = experimental::attn_merge_grid(&p.shape, n_q)?;
        let a = Attend { p, q, table, ids, steps, cap, n_q, n_chunks: chunk_grid[0] as u64 };
        let chunk = a.chunk_scratch(a.chunk(self, pools)?, scratch)?.finish(chunk_grid)?;
        let merge = a.merge(self, scratch, out)?.finish(merge_grid)?;
        self.run(vec![chunk, merge])
    }
}
