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

    pub(super) fn expect(&self, program: Program) -> Result<()> {
        if self.program != program {
            return invalid("this facade call belongs to a different experimental program");
        }
        Ok(())
    }

    pub(super) fn call(&self, entry: usize) -> Call<'_, 'c> {
        Call {
            gpu: self,
            entry,
            args: Vec::new(),
            kinds: Vec::new(),
            admitted: Vec::new(),
        }
    }

    /// Launch every entry in order and drain with exactly one synchronize.
    pub(super) fn run(&self, mut launches: Vec<Launch>) -> Result<()> {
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

    /// `kv_gather_q8_step`: dequantize the selected cells into fp16 scratch (K and V of the same pool).
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn q8_gather_step(
        &self,
        p: &Paged,
        k_q: &DeviceBuffer<'_>,
        v_q: &DeviceBuffer<'_>,
        k_scale: &DeviceBuffer<'_>,
        v_scale: &DeviceBuffer<'_>,
        table: &DeviceBuffer<'_>,
        ids: &DeviceBuffer<'_>,
        step: &DeviceBuffer<'_>,
        max_ids: u64,
        k_scratch: &mut DeviceBuffer<'_>,
        v_scratch: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::KvQ8)?;
        let grid = experimental::q8_gather_grid(max_ids, &p.shape)?;
        let codes = p.shape.q8_code_bytes(p.pages);
        let scales = p.shape.q8_scale_bytes(p.pages);
        let scratch = p.shape.gather_scratch_bytes(max_ids);
        let launch = self
            .call(Q8_GATHER_STEP)
            .ro(k_q, codes)?
            .ro(v_q, codes)?
            .ro(k_scale, scales)?
            .ro(v_scale, scales)?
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

    // --------------------------------------------------------------------------------- KV streaming

    /// `kv_stream_reset`: every block non-resident, every slot free, clock state zero.
    pub fn stream_reset(
        &self,
        map: &mut StreamMap<'_, '_>,
        n_blocks: u64,
        n_slots: u64,
    ) -> Result<()> {
        self.expect(Program::KvStream)?;
        let launch = map
            .bind(self.call(STREAM_RESET), n_blocks, n_slots, false)?
            .i64(i64_of(n_blocks)?)
            .i64(i64_of(n_slots)?)
            .finish(experimental::STREAM_RESET_GRID)?;
        self.run(vec![launch])
    }

    /// `kv_stream_resolve` followed by `copy_kernel`: map this call's block ids to slots (CLOCK), then copy the
    /// missed blocks from the host-tier arrays into the slot arrays, under one drain. `host` and `slots` hold
    /// the streamed format's arrays in the order of `stream_runs`.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn stream_resolve(
        &self,
        map: &mut StreamMap<'_, '_>,
        format: StreamFormat,
        shape: &KvShape,
        n_blocks: u64,
        n_slots: u64,
        ids: &DeviceBuffer<'_>,
        steps: &DeviceBuffer<'_>,
        n_q: u64,
        cap: u64,
        host: &[&DeviceBuffer<'_>],
        slots: &mut [&mut DeviceBuffer<'_>],
    ) -> Result<()> {
        self.expect(Program::KvStream)?;
        experimental::check_stream_resolve(shape, n_slots, n_q, cap)?;
        let runs = stream_runs(&shape.as_qsa(), format);
        if host.len() != runs.len() || slots.len() != runs.len() || runs.len() > 4 {
            return invalid("kv_stream: host/slot array counts differ from the format's runs");
        }
        let resolve = map
            .bind(self.call(STREAM_RESOLVE), n_blocks, n_slots, true)?
            .i64(i64_of(n_slots)?)
            .ro(ids, n_q * cap * 4)?
            .ro(steps, n_q * STEP_BYTES)?
            .i32(i32_of(n_q)?)
            .i32(i32_of(cap)?)
            .i32(shape.page_size as i32)
            .finish(experimental::STREAM_RESOLVE_GRID)?;
        let mut copy = self
            .call(STREAM_COPY)
            .rw(&*map.ctl, CTL_INTS as u64 * 4)?
            .rw(&*map.miss_block, n_slots * 4)?
            .rw(&*map.miss_slot, n_slots * 4)?;
        for i in 0..4 {
            copy = match (host.get(i), runs.get(i)) {
                (Some(h), Some(run)) => copy.ro(h, n_blocks * run.1)?,
                _ => copy.null(),
            };
        }
        for i in 0..4 {
            copy = match (slots.get(i), runs.get(i)) {
                (Some(s), Some(run)) => copy.rw(s, n_slots * run.1)?,
                _ => copy.null(),
            };
        }
        for i in 0..4 {
            copy = copy.i32(runs.get(i).map_or(0, |r| r.1 as i32));
        }
        let copy = copy
            .i32(runs.len() as i32)
            .finish(experimental::STREAM_COPY_GRID)?;
        self.run(vec![resolve, copy])
    }

    /// `kv_ring_table`: the ring layout's fixed block -> slot table (`block % n_slots`).
    pub fn ring_table(
        &self,
        table: &mut DeviceBuffer<'_>,
        n_blocks: u64,
        n_slots: u64,
    ) -> Result<()> {
        self.expect(Program::KvStream)?;
        if n_blocks == 0 || n_slots == 0 {
            return invalid("kv ring: empty table");
        }
        let launch = self
            .call(RING_TABLE)
            .rw(table, n_blocks * 4)?
            .i64(i64_of(n_blocks)?)
            .i64(i64_of(n_slots)?)
            .finish(experimental::RING_TABLE_GRID)?;
        self.run(vec![launch])
    }

    /// `leleka_kv_copy_u4`: grid-stride copy of `n_u4` 16-byte units (stands in for `cudaMemcpyAsync` in
    /// `kv_ring_restore` / `kv_stage_from_host`; `src` and `dst` must not overlap).
    pub fn copy_u4(
        &self,
        src: &DeviceBuffer<'_>,
        dst: &mut DeviceBuffer<'_>,
        n_u4: u64,
    ) -> Result<()> {
        self.expect(Program::KvStream)?;
        let grid = experimental::copy_u4_grid(n_u4)?;
        let launch = self
            .call(COPY_U4)
            .ro(src, n_u4 * 16)?
            .rw(dst, n_u4 * 16)?
            .i64(i64_of(n_u4)?)
            .finish(grid)?;
        self.run(vec![launch])
    }

    // ------------------------------------------------------------------------------------- keyless

    /// `keyless_route_query`: rotate each head's query through its routing matrix (`[heads][256][256]` f32)
    /// in place; `q` is `[token][head][256]`.
    pub fn keyless_route_query(
        &self,
        q: &mut DeviceBuffer<'_>,
        matrices: &DeviceBuffer<'_>,
        tokens: u64,
        heads: u64,
    ) -> Result<()> {
        self.expect(Program::Keyless)?;
        let grid = experimental::keyless_grid(tokens, heads)?;
        let launch = self
            .call(KEYLESS_ROUTE)
            .rw(q, tokens * heads * 256 * 4)?
            .ro(matrices, experimental::keyless_matrices_bytes(heads))?
            .i32(i32_of(heads)?)
            .finish(grid)?;
        self.run(vec![launch])
    }

    // --------------------------------------------------------------------------------------- cvec

    /// `cvec_apply` on `tokens` residual rows of `hc` streams of `n_embd`: `mode` 0 projects the direction out,
    /// 1 adds it; an optional pending FFN write `(bo, bo_ld, inj, inj_ld)` is folded in first.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn cvec_apply(
        &self,
        r: &mut DeviceBuffer<'_>,
        dir: &DeviceBuffer<'_>,
        s_l: &DeviceBuffer<'_>,
        on: &DeviceBuffer<'_>,
        mode: leleka_experimental_ref::cvec::CvecMode,
        layer: u64,
        n_layers: u64,
        n_embd: u64,
        hc: u64,
        tokens: u64,
        r_ld: u64,
        pending: Option<(&DeviceBuffer<'_>, u64, &DeviceBuffer<'_>, u64)>,
    ) -> Result<()> {
        self.expect(Program::Cvec)?;
        let grid = experimental::cvec_grid(hc, tokens, n_embd)?;
        if layer >= n_layers || r_ld < hc * n_embd {
            return invalid("control vector: layer or row stride out of range");
        }
        let rows = |ld: u64, width: u64| (tokens - 1) * ld + width;
        let mut c = self
            .call(CVEC_APPLY)
            .rw(r, rows(r_ld, hc * n_embd) * 4)?
            .ro(dir, n_layers * n_embd * 4)?
            .ro(s_l, n_layers * 4)?
            .ro(on, 4)?
            .i32(mode as i32)
            .i64(i64_of(layer)?)
            .i32(i32_of(n_embd)?)
            .i32(i32_of(hc)?)
            .i64(i64_of(r_ld)?);
        match pending {
            Some((bo, bo_ld, inj, inj_ld)) => {
                if bo_ld < n_embd || inj_ld < hc {
                    return invalid("control vector: pending-write strides are too small");
                }
                c = c.ro(bo, rows(bo_ld, n_embd) * 4)?.i64(i64_of(bo_ld)?);
                c = c.ro(inj, rows(inj_ld, hc) * 4)?.i64(i64_of(inj_ld)?);
            }
            None => c = c.null().i64(0).null().i64(0),
        }
        let launch = c.i32(i32::from(pending.is_some())).finish(grid)?;
        self.run(vec![launch])
    }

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
