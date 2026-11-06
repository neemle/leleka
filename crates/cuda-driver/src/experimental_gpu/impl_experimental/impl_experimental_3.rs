//! Moved out of the parent module by STRA-338: impl Experimental (3).

#[allow(unused_imports)]
use super::*;

mod attend_inputs;
use attend_inputs::Attend;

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
        let a = Attend { p, q, table, ids, steps, cap, n_q, n_chunks: chunk_grid[0] as u64 };
        let chunk = a.chunk_scratch(a.chunk(self, pools)?, scratch)?.finish(chunk_grid)?;
        let merge = a.merge(self, scratch, out)?.finish(merge_grid)?;
        self.run(vec![chunk, merge])
    }
}
