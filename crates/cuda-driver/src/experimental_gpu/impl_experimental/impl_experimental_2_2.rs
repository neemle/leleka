//! Moved out of the parent module by STRA-338: impl Experimental (2).

#[allow(unused_imports)]
use super::*;

impl<'c> Experimental<'c> {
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
        let (codes, scales) = (p.shape.q8_code_bytes(p.pages), p.shape.q8_scale_bytes(p.pages));
        let scratch = p.shape.gather_scratch_bytes(max_ids);
        let reads =
            self.call(Q8_GATHER_STEP).ro(k_q, codes)?.ro(v_q, codes)?.ro(k_scale, scales)?.ro(v_scale, scales)?;
        let reads = reads.ro(table, p.table_entries * 4)?.ro(ids, max_ids * 4)?.ro(step, STEP_BYTES)?;
        let launch = reads.shape_scalars(&p.shape).rw(k_scratch, scratch)?.rw(v_scratch, scratch)?.finish(grid)?;
        self.run(vec![launch])
    }

    // --------------------------------------------------------------------------------- KV streaming

    /// `kv_stream_reset`: every block non-resident, every slot free, clock state zero.
    pub fn stream_reset(&self, map: &mut StreamMap<'_, '_>, n_blocks: u64, n_slots: u64) -> Result<()> {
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
        let call = map.bind(self.call(STREAM_RESOLVE), n_blocks, n_slots, true)?;
        let call = call.i64(i64_of(n_slots)?).ro(ids, n_q * cap * 4)?.ro(steps, n_q * STEP_BYTES)?;
        let resolve = call.i32(i32_of(n_q)?).i32(i32_of(cap)?).i32(shape.page_size as i32);
        let resolve = resolve.finish(experimental::STREAM_RESOLVE_GRID)?;
        let copy = self.stream_copy(map, &runs, host, slots, n_blocks, n_slots)?;
        self.run(vec![resolve, copy])
    }

    /// The `copy_kernel` launch of `stream_resolve`: the miss list, the host and slot arrays, the run widths.
    fn stream_copy(
        &self,
        map: &StreamMap<'_, '_>,
        runs: &[(&'static str, u64)],
        host: &[&DeviceBuffer<'_>],
        slots: &[&mut DeviceBuffer<'_>],
        n_blocks: u64,
        n_slots: u64,
    ) -> Result<Launch> {
        let copy = self
            .call(STREAM_COPY)
            .rw(&*map.ctl, CTL_INTS as u64 * 4)?
            .rw(&*map.miss_block, n_slots * 4)?
            .rw(&*map.miss_slot, n_slots * 4)?;
        let mut copy = Self::stream_copy_arrays(copy, runs, host, slots, n_blocks, n_slots)?;
        for i in 0..4 {
            copy = copy.i32(runs.get(i).map_or(0, |r| r.1 as i32));
        }
        copy.i32(runs.len() as i32).finish(experimental::STREAM_COPY_GRID)
    }

    /// Up to four host-tier arrays then up to four slot arrays, a null pointer for each run the format lacks.
    fn stream_copy_arrays<'g>(
        mut copy: Call<'g, 'c>,
        runs: &[(&'static str, u64)],
        host: &[&DeviceBuffer<'_>],
        slots: &[&mut DeviceBuffer<'_>],
        n_blocks: u64,
        n_slots: u64,
    ) -> Result<Call<'g, 'c>> {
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
        Ok(copy)
    }

    /// `kv_ring_table`: the ring layout's fixed block -> slot table (`block % n_slots`).
    pub fn ring_table(&self, table: &mut DeviceBuffer<'_>, n_blocks: u64, n_slots: u64) -> Result<()> {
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
    pub fn copy_u4(&self, src: &DeviceBuffer<'_>, dst: &mut DeviceBuffer<'_>, n_u4: u64) -> Result<()> {
        self.expect(Program::KvStream)?;
        let grid = experimental::copy_u4_grid(n_u4)?;
        let launch = self.call(COPY_U4).ro(src, n_u4 * 16)?.rw(dst, n_u4 * 16)?.i64(i64_of(n_u4)?).finish(grid)?;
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
        let dims = CvecDims { n_embd, hc, tokens, layer, n_layers, r_ld };
        let c = dims.head(self.call(CVEC_APPLY), r, dir, s_l, on, mode)?;
        let launch = dims.pending(c, pending)?.i32(i32::from(pending.is_some())).finish(grid)?;
        self.run(vec![launch])
    }
}

/// The geometry of one `cvec_apply`: `tokens` residual rows of `hc` streams of `n_embd`, at row stride `r_ld`.
struct CvecDims {
    n_embd: u64,
    hc: u64,
    tokens: u64,
    layer: u64,
    n_layers: u64,
    r_ld: u64,
}

impl CvecDims {
    /// Elements spanned by `tokens` rows of `width` at row stride `ld`.
    fn rows(&self, ld: u64, width: u64) -> u64 {
        (self.tokens - 1) * ld + width
    }

    /// The residual, direction, layer-scale and on-flag pointers, then mode, layer, width, streams and row stride.
    fn head<'g, 'c>(
        &self,
        c: Call<'g, 'c>,
        r: &DeviceBuffer<'_>,
        dir: &DeviceBuffer<'_>,
        s_l: &DeviceBuffer<'_>,
        on: &DeviceBuffer<'_>,
        mode: leleka_experimental_ref::cvec::CvecMode,
    ) -> Result<Call<'g, 'c>> {
        Ok(c.rw(r, self.rows(self.r_ld, self.hc * self.n_embd) * 4)?
            .ro(dir, self.n_layers * self.n_embd * 4)?
            .ro(s_l, self.n_layers * 4)?
            .ro(on, 4)?
            .i32(mode as i32)
            .i64(i64_of(self.layer)?)
            .i32(i32_of(self.n_embd)?)
            .i32(i32_of(self.hc)?)
            .i64(i64_of(self.r_ld)?))
    }

    /// The optional pending FFN write `(bo, bo_ld, inj, inj_ld)`, folded in first (null pointers when absent).
    fn pending<'g, 'c>(
        &self,
        c: Call<'g, 'c>,
        pending: Option<(&DeviceBuffer<'_>, u64, &DeviceBuffer<'_>, u64)>,
    ) -> Result<Call<'g, 'c>> {
        match pending {
            Some((bo, bo_ld, inj, inj_ld)) => {
                if bo_ld < self.n_embd || inj_ld < self.hc {
                    return invalid("control vector: pending-write strides are too small");
                }
                let c = c.ro(bo, self.rows(bo_ld, self.n_embd) * 4)?.i64(i64_of(bo_ld)?);
                Ok(c.ro(inj, self.rows(inj_ld, self.hc) * 4)?.i64(i64_of(inj_ld)?))
            }
            None => Ok(c.null().i64(0).null().i64(0)),
        }
    }
}
