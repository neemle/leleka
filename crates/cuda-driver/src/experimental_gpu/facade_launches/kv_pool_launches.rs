//! Opening the program, the call builder entry, the FWHT launch and the Q4_0 / INT8 pool append and gather launches.

use super::{
    BatchRows, Call, Context, DeviceBuffer, Error, Experimental, FWHT256, GatherIndex, KvPair, KvShape, Launch, OptIn,
    PageStep, Paged, Program, Q4_APPEND_BATCH, Q4_APPEND_STEP, Q4_GATHER_STEP, Q8_APPEND_STEP, Q8PoolAppend, Result,
    STEP_BYTES, experimental, i64_of, invalid,
};

mod call_shape;
mod step_operands;
use step_operands::{Q4Batch, Q4Gather, Q8Step};

impl<'c> Experimental<'c> {
    /// Load (once) and return the cached program. Fails closed with `NotEnabled` / `Unpinned`.
    pub fn open(context: &'c Context<'c>, program: Program, opt_in: &OptIn) -> Result<Self> {
        let loaded = context.experimental_program(program, opt_in)?;
        Ok(Self { context, program, loaded })
    }

    /// The module is owned by the context and unloaded by `Context::close`.
    pub fn close(self) -> Result<()> {
        Ok(())
    }

    pub(in super::super) fn expect(&self, program: Program) -> Result<()> {
        if self.program != program {
            return invalid("this facade call belongs to a different experimental program");
        }
        Ok(())
    }

    pub(in super::super) fn call(&self, entry: usize) -> Call<'_, 'c> {
        Call { gpu: self, entry, args: Vec::new(), kinds: Vec::new(), admitted: Vec::new() }
    }

    /// Launch every entry in order and drain with exactly one synchronize.
    pub(in super::super) fn run(&self, mut launches: Vec<Launch>) -> Result<()> {
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let guard = context.enter()?;
        let mut launch = Ok(());
        for l in &mut launches {
            launch = context.driver.api.launch_kar_levels(l.function, l.grid, l.block, &mut l.args);
            if launch.is_err() {
                break;
            }
        }
        context.complete_launch(launch, launches, guard).map_err(Into::into)
    }

    // ------------------------------------------------------------------------------------- FWHT-256

    /// `fwht256_cuda`: orthonormal Walsh-Hadamard transform of `rows` rows of 256 floats (scale 1/16; the
    /// transform is its own inverse). `src` and `dst` must not overlap.
    pub fn fwht256(&self, src: &DeviceBuffer<'_>, dst: &mut DeviceBuffer<'_>, rows: u64) -> Result<()> {
        self.expect(Program::KvQ4)?;
        let grid = experimental::fwht_grid(rows)?;
        let bytes = experimental::fwht_bytes(rows);
        let launch = self.call(FWHT256).ro(src, bytes)?.rw(dst, bytes)?.i64(i64_of(rows)?).finish(grid)?;
        self.run(vec![launch])
    }

    // ------------------------------------------------------------------------------------ Q4_0 pool

    /// `kv_append_q4_step`: quantize one new cell (position and page table from the device `step` record) into
    /// the Q4_0 pools. Host write-through is off (null mapped pointers).
    pub fn q4_append_step(
        &self,
        p: &Paged,
        pools: KvPair<&mut DeviceBuffer<'_>>,
        page_step: PageStep<'_, '_>,
        current_rows: KvPair<&DeviceBuffer<'_>>,
    ) -> Result<()> {
        let KvPair { keys: k_q4, values: v_q4 } = pools;
        let PageStep { table, step } = page_step;
        let KvPair { keys: kcur, values: vcur } = current_rows;
        self.expect(Program::KvQ4)?;
        let grid = experimental::q4_step_grid(&p.shape)?;
        let cell = p.shape.kv_heads as u64 * p.shape.head_dim as u64 * 4;
        let launch = self
            .call(Q4_APPEND_STEP)
            .rw(k_q4, p.shape.q4_bytes(p.pages))?
            .rw(v_q4, p.shape.q4_bytes(p.pages))?
            .ro(table, p.table_entries * 4)?
            .ro(step, STEP_BYTES)?
            .ro(kcur, cell)?
            .ro(vcur, cell)?
            .i32(p.shape.kv_heads as i32)
            .i32(p.shape.head_dim as i32)
            .i32(p.shape.page_size as i32)
            .null()
            .null()
            .finish(grid)?;
        self.run(vec![launch])
    }

    /// `kv_append_q4` (prefill): `tokens` cells starting at `pos0`; K and V are `[token][kv_head][head_dim]`.
    /// Two launches (`is_v` 0 then 1) under one drain, as the Original does.
    pub fn q4_append_batch(
        &self,
        p: &Paged,
        pools: KvPair<&mut DeviceBuffer<'_>>,
        table: &DeviceBuffer<'_>,
        rows: BatchRows<'_, '_>,
    ) -> Result<()> {
        let KvPair { keys: k_q4, values: v_q4 } = pools;
        let BatchRows { first_position: pos0, tokens, keys: k, values: v } = rows;
        self.expect(Program::KvQ4)?;
        if pos0 < 0 {
            return invalid("q4 append: negative start position");
        }
        let grid = experimental::q4_batch_grid(tokens, &p.shape)?;
        let row_bytes = tokens * p.shape.kv_heads as u64 * p.shape.head_dim as u64 * 4;
        let batch = Q4Batch { p, k_q4: &*k_q4, v_q4: &*v_q4, table, k, v, pos0, rows: row_bytes, grid };
        let mut launches = Vec::new();
        for is_v in 0..2 {
            launches.push(batch.launch(self, is_v)?);
        }
        self.run(launches)
    }

    /// `kv_gather_q4_step`: dequantize the selected cells (device `ids`) into fp16 `[id][kv_head][head_dim]`.
    pub fn q4_gather_step(
        &self,
        p: &Paged,
        pools: KvPair<&DeviceBuffer<'_>>,
        index: GatherIndex<'_, '_>,
        scratch: KvPair<&mut DeviceBuffer<'_>>,
    ) -> Result<()> {
        let KvPair { keys: k_q4, values: v_q4 } = pools;
        let GatherIndex { table, ids, step, max_ids } = index;
        let KvPair { keys: k_scratch, values: v_scratch } = scratch;
        self.expect(Program::KvQ4)?;
        let grid = experimental::q4_gather_grid(max_ids, &p.shape)?;
        let gather =
            Q4Gather { p, k_q4, v_q4, table, ids, step, max_ids, k_scratch: &*k_scratch, v_scratch: &*v_scratch };
        self.run(vec![gather.launch(self, grid)?])
    }

    // ------------------------------------------------------------------------------------ INT8 pool

    /// `kv_append_q8_step`. With `keys == None` the cache is V-only (keyless): no K codes, scales or K input.
    pub fn q8_append_step(
        &self,
        p: &Paged,
        keys: Option<Q8PoolAppend<'_, '_>>,
        values: Q8PoolAppend<'_, '_>,
        page_step: PageStep<'_, '_>,
    ) -> Result<()> {
        let Q8PoolAppend { codes: v_q, scales: v_scale, current_row: vcur } = values;
        let PageStep { table, step } = page_step;
        self.expect(Program::KvQ8)?;
        let grid = experimental::q8_step_grid(&p.shape, keys.is_some())?;
        let operands = Q8Step { p, v_q: &*v_q, v_scale: &*v_scale, table, step };
        let c = self.call(Q8_APPEND_STEP);
        let c = match keys {
            Some(Q8PoolAppend { codes: k_q, scales: k_scale, current_row: kcur }) => {
                operands.keyed(c, k_q, k_scale, kcur)?
            }
            None => operands.keyless(c)?,
        };
        let launch = c.ro(vcur, operands.cell())?.shape_scalars(&p.shape).nulls(4).finish(grid)?;
        self.run(vec![launch])
    }
}
