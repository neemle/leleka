//! Moved out of the parent module by STRA-338: impl Experimental.

#[allow(unused_imports)]
use super::*;



impl<'c> Experimental<'c> {
    /// Load (once) and return the cached program. Fails closed with `NotEnabled` / `Unpinned`.
    pub fn open(context: &'c Context<'c>, program: Program, opt_in: &OptIn) -> Result<Self> {
        let loaded = context.experimental_program(program, opt_in)?;
        Ok(Self {
            context,
            program,
            loaded,
        })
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
        Call {
            gpu: self,
            entry,
            args: Vec::new(),
            kinds: Vec::new(),
            admitted: Vec::new(),
        }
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
            launch = context
                .driver
                .api
                .launch_kar_levels(l.function, l.grid, l.block, &mut l.args);
            if launch.is_err() {
                break;
            }
        }
        context
            .complete_launch(launch, launches, guard)
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------------------------- FWHT-256

    /// `fwht256_cuda`: orthonormal Walsh-Hadamard transform of `rows` rows of 256 floats (scale 1/16; the
    /// transform is its own inverse). `src` and `dst` must not overlap.
    pub fn fwht256(
        &self,
        src: &DeviceBuffer<'_>,
        dst: &mut DeviceBuffer<'_>,
        rows: u64,
    ) -> Result<()> {
        self.expect(Program::KvQ4)?;
        let grid = experimental::fwht_grid(rows)?;
        let bytes = experimental::fwht_bytes(rows);
        let launch = self
            .call(FWHT256)
            .ro(src, bytes)?
            .rw(dst, bytes)?
            .i64(i64_of(rows)?)
            .finish(grid)?;
        self.run(vec![launch])
    }

    // ------------------------------------------------------------------------------------ Q4_0 pool

    /// `kv_append_q4_step`: quantize one new cell (position and page table from the device `step` record) into
    /// the Q4_0 pools. Host write-through is off (null mapped pointers).
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn q4_append_step(
        &self,
        p: &Paged,
        k_q4: &mut DeviceBuffer<'_>,
        v_q4: &mut DeviceBuffer<'_>,
        table: &DeviceBuffer<'_>,
        step: &DeviceBuffer<'_>,
        kcur: &DeviceBuffer<'_>,
        vcur: &DeviceBuffer<'_>,
    ) -> Result<()> {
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
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn q4_append_batch(
        &self,
        p: &Paged,
        k_q4: &mut DeviceBuffer<'_>,
        v_q4: &mut DeviceBuffer<'_>,
        table: &DeviceBuffer<'_>,
        pos0: i64,
        tokens: u64,
        k: &DeviceBuffer<'_>,
        v: &DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::KvQ4)?;
        if pos0 < 0 {
            return invalid("q4 append: negative start position");
        }
        let grid = experimental::q4_batch_grid(tokens, &p.shape)?;
        let rows = tokens * p.shape.kv_heads as u64 * p.shape.head_dim as u64 * 4;
        let mut launches = Vec::new();
        for is_v in 0..2 {
            launches.push(
                self.call(Q4_APPEND_BATCH)
                    .rw(k_q4, p.shape.q4_bytes(p.pages))?
                    .rw(v_q4, p.shape.q4_bytes(p.pages))?
                    .ro(table, p.table_entries * 4)?
                    .i64(pos0)
                    .ro(k, rows)?
                    .ro(v, rows)?
                    .i32(p.shape.kv_heads as i32)
                    .i32(p.shape.head_dim as i32)
                    .i32(p.shape.page_size as i32)
                    .i32(is_v)
                    .null()
                    .null()
                    .null()
                    .null()
                    .finish(grid)?,
            );
        }
        self.run(launches)
    }

    /// `kv_gather_q4_step`: dequantize the selected cells (device `ids`) into fp16 `[id][kv_head][head_dim]`.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn q4_gather_step(
        &self,
        p: &Paged,
        k_q4: &DeviceBuffer<'_>,
        v_q4: &DeviceBuffer<'_>,
        table: &DeviceBuffer<'_>,
        ids: &DeviceBuffer<'_>,
        step: &DeviceBuffer<'_>,
        max_ids: u64,
        k_scratch: &mut DeviceBuffer<'_>,
        v_scratch: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::KvQ4)?;
        let grid = experimental::q4_gather_grid(max_ids, &p.shape)?;
        let scratch = p.shape.gather_scratch_bytes(max_ids);
        let launch = self
            .call(Q4_GATHER_STEP)
            .ro(k_q4, p.shape.q4_bytes(p.pages))?
            .ro(v_q4, p.shape.q4_bytes(p.pages))?
            .ro(table, p.table_entries * 4)?
            .ro(ids, max_ids * 4)?
            .ro(step, STEP_BYTES)?
            .i32(p.shape.kv_heads as i32)
            .i32(p.shape.head_dim as i32)
            .i32(p.shape.page_size as i32)
            .rw(k_scratch, scratch)?
            .rw(v_scratch, scratch)?
            .finish(grid)?;
        self.run(vec![launch])
    }

    // ------------------------------------------------------------------------------------ INT8 pool

    /// `kv_append_q8_step`. With `keys == None` the cache is V-only (keyless): no K codes, scales or K input.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn q8_append_step(
        &self,
        p: &Paged,
        keys: Option<(
            &mut DeviceBuffer<'_>,
            &mut DeviceBuffer<'_>,
            &DeviceBuffer<'_>,
        )>,
        v_q: &mut DeviceBuffer<'_>,
        v_scale: &mut DeviceBuffer<'_>,
        table: &DeviceBuffer<'_>,
        step: &DeviceBuffer<'_>,
        vcur: &DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::KvQ8)?;
        let grid = experimental::q8_step_grid(&p.shape, keys.is_some())?;
        let codes = p.shape.q8_code_bytes(p.pages);
        let scales = p.shape.q8_scale_bytes(p.pages);
        let cell = p.shape.kv_heads as u64 * p.shape.head_dim as u64 * 4;
        let mut c = self.call(Q8_APPEND_STEP);
        match keys {
            Some((k_q, k_scale, kcur)) => {
                c = c.rw(k_q, codes)?.rw(v_q, codes)?.rw(k_scale, scales)?;
                c = c
                    .rw(v_scale, scales)?
                    .ro(table, p.table_entries * 4)?
                    .ro(step, STEP_BYTES)?;
                c = c.ro(kcur, cell)?;
            }
            None => {
                c = c.null().rw(v_q, codes)?.null().rw(v_scale, scales)?;
                c = c
                    .ro(table, p.table_entries * 4)?
                    .ro(step, STEP_BYTES)?
                    .null();
            }
        }
        let launch = c
            .ro(vcur, cell)?
            .i32(p.shape.kv_heads as i32)
            .i32(p.shape.head_dim as i32)
            .i32(p.shape.page_size as i32)
            .null()
            .null()
            .null()
            .null()
            .finish(grid)?;
        self.run(vec![launch])
    }
}
