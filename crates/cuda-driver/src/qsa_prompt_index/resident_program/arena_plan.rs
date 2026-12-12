//! Launch plan of `run_resident_arena` (STRA-338): the program is recorded here in the order of the former single
//! function; the submission and the checks stay in `qsa_prompt_index_workspace.rs`.

use super::{A, Arguments, CAP, Error, Launch, QsaPromptIndexWorkspace, Result, ffi, max_blocks};
use crate::qsa_prompt_index::query_rows::QueryRows;
use leleka_cuda_model::serving_context::ServingContext;

/// A launch of `qsa_late.cu`: (position in `commands` it runs before, grid, entry, block, arguments).
pub(super) type LateLaunch = (usize, u32, usize, u32, crate::ple_batch_ffi::KernelArguments);

/// The deferred `qsa_late.cu` launches and how many of them have run: they interleave with the recorded commands.
pub(super) struct LateQueue<'a> {
    pub(super) launches: &'a mut [LateLaunch],
    pub(super) next: usize,
}

/// The rotary parameters of a decode step: the angle base and the device span of the per-head position words.
#[derive(Clone, Copy)]
struct DecodeRope {
    theta: f32,
    positions: ffi::BufferHandle,
}

/// The arguments of `run_resident_arena`.
#[derive(Clone, Copy)]
pub(super) struct ArenaCall {
    pub(super) p0: u32,
    pub(super) t: u32,
    pub(super) raw: ffi::BufferHandle,
    pub(super) qfull: ffi::BufferHandle,
    pub(super) iq: ffi::BufferHandle,
    pub(super) gamma: [ffi::BufferHandle; 4],
    pub(super) out: [ffi::BufferHandle; 5],
    pub(super) decode: bool,
}

/// The call plus the buffers and scalars every launch of the program reads.
#[derive(Clone, Copy)]
pub(super) struct ArenaIo {
    call: ArenaCall,
    pub(super) status: ffi::BufferHandle,
    pub(super) theta: f32,
    pub(super) positions: Option<ffi::BufferHandle>,
    pub(super) pooled: ffi::BufferHandle,
    pub(super) tail: ffi::BufferHandle,
    pub(super) dead: ffi::BufferHandle,
}

impl std::ops::Deref for ArenaIo {
    type Target = ArenaCall;
    fn deref(&self) -> &ArenaCall {
        &self.call
    }
}

/// The launches of one resident arena run, in submission order.
pub(super) struct ArenaPlan {
    pub(super) commands: Vec<(Launch, Arguments)>,
    pub(super) late: Vec<LateLaunch>,
    pushed: usize,
    /// The serving context of the Context the program is planned for (launch geometry and RoPE constants).
    serving: ServingContext,
}

/// One 256-row tile of the score selection.
struct Tile {
    count: usize,
    ct: u32,
    iq: ffi::BufferHandle,
    steps: ffi::BufferHandle,
    ids: ffi::BufferHandle,
    reach: usize,
    scores: ffi::BufferHandle,
}

impl ArenaPlan {
    pub(super) fn new(n: usize, serving: ServingContext) -> Result<Self> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(32 + 4 * n.div_ceil(256)).map_err(|_| Error::HostAllocation)?;
        Ok(Self { commands, late: Vec::new(), pushed: 0, serving })
    }
    fn push(&mut self, shape: Launch, args: Vec<A>) -> Result<()> {
        self.commands.push((shape, Arguments::for_launch(&self.serving, shape, args)?));
        self.pushed += 1;
        Ok(())
    }
    fn defer(&mut self, grid: u32, entry: usize, block: u32, args: crate::ple_batch_ffi::KernelArguments) {
        self.late.push((self.pushed, grid, entry, block, args));
    }
    fn scan(&mut self, io: &ArenaIo, data: ffi::BufferHandle, count: usize, slot: u32) -> Result<()> {
        let args = vec![A::Address(data), A::I64(count as i64), A::Address(io.status), A::U32(slot)];
        self.push(Launch::Scan(count as u32), args)
    }
    fn norm_rope(
        &mut self,
        io: &ArenaIo,
        data: ffi::BufferHandle,
        gamma: ffi::BufferHandle,
        shape: [i64; 3],
    ) -> Result<()> {
        match io.positions {
            Some(positions) => self.norm_rope_decode(DecodeRope { theta: io.theta, positions }, data, gamma, shape),
            None => self.norm_rope_prompt(io, data, gamma, shape),
        }
    }
    fn norm_rope_decode(
        &mut self,
        rope: DecodeRope,
        data: ffi::BufferHandle,
        gamma: ffi::BufferHandle,
        shape: [i64; 3],
    ) -> Result<()> {
        let DecodeRope { theta, positions } = rope;
        let [heads, width, _] = shape;
        let (d, g, w) = (A::Address(data), A::Address(gamma), width as i32);
        self.push(Launch::DecodeRms(heads as u32), vec![d, g, A::Address(data), A::I32(w), A::F32(1e-6)])?;
        let args = vec![
            A::Address(data),
            A::Address(data),
            A::I32(heads as i32),
            A::I32(w),
            A::F32(theta),
            A::Address(positions),
        ];
        self.push(Launch::DecodeRope(heads as u32), args)
    }
    fn norm_rope_prompt(
        &mut self,
        io: &ArenaIo,
        data: ffi::BufferHandle,
        gamma: ffi::BufferHandle,
        shape: [i64; 3],
    ) -> Result<()> {
        let [heads, width, stride] = shape;
        let (d, g) = (A::Address(data), A::Address(gamma));
        self.push(Launch::Rms(io.t * heads as u32), vec![d, g, A::I64(width), A::I64(width), A::F32(1e-6)])?;
        let args = vec![
            A::Address(data),
            A::I64(heads),
            A::I64(width),
            A::I64(stride),
            A::I64(io.p0 as i64),
            A::F32(io.theta),
        ];
        self.push(Launch::Rope(io.t * heads as u32), args)
    }
}

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    pub(super) fn arena_io(&self, call: ArenaCall, status: ffi::BufferHandle) -> Result<(ArenaIo, Vec<u8>)> {
        let theta = crate::qsa_index_ffi::theta();
        if !theta.is_finite() || theta <= 0.0 {
            return Err(Error::InvalidDriverValue("QSA theta"));
        }
        let (bytes, positions) = self.decode_positions(&call)?;
        let pooled = self.handle(0, self.sizes[0])?;
        let tail = self.handle(1, self.sizes[1])?;
        let dead = self.handle(2, self.sizes[2])?;
        Ok((ArenaIo { call, status, theta, positions, pooled, tail, dead }, bytes))
    }
    fn decode_positions(&self, call: &ArenaCall) -> Result<(Vec<u8>, Option<ffi::BufferHandle>)> {
        let mut bytes = Vec::new();
        if !call.decode {
            return Ok((bytes, None));
        }
        bytes.try_reserve_exact(24 * 4).map_err(|_| Error::HostAllocation)?;
        for _ in 0..24 {
            bytes.extend((call.p0 as i32).to_le_bytes());
        }
        let n = call.t as usize;
        let b = self.buffers[4].as_ref().ok_or(Error::ContextPoisoned)?;
        let full = self.handle(4, self.sizes[4])?;
        let h = full.checked_subspan(b.len(), self.sizes[4] - 24 * 4, 24 * 4)?;
        h.validate_projection_extent(24 * 4, 4)?;
        if h.overlaps(24 * 4, self.handle(4, n * 128 * 4)?, n * 128 * 4) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((bytes, Some(h)))
    }
    /// Records the whole index program of the call (the order of the former single function).
    pub(super) fn plan_arena(&self, plan: &mut ArenaPlan, io: &ArenaIo, fast_select: bool) -> Result<()> {
        let n = io.t as usize;
        self.plan_projections(plan, io)?;
        if io.decode {
            self.plan_decode_append(plan, io)?;
        } else {
            self.plan_prompt_append(plan, io)?;
        }
        let nb = (io.p0 as usize + n) / 4;
        for (h, count) in [(io.pooled, (nb + 1) * 128), (io.tail, 384), (io.dead, 128)] {
            plan.scan(io, h, count, 3)?;
        }
        self.plan_tiles(plan, io, fast_select)?;
        plan.scan(io, io.raw, n * 128, 5)
    }
    fn plan_projections(&self, plan: &mut ArenaPlan, io: &ArenaIo) -> Result<()> {
        let n = io.t as usize;
        plan.norm_rope(io, io.out[0], io.gamma[1], [2, 256, 512])?;
        plan.scan(io, io.out[0], n * 512, 0)?;
        // the query rows of the kernel set the program runs on (16 heads on Qwen4-35B, 24 on Flash-Next)
        let rows = QueryRows::of(plan.serving.kernel_set.geometry.dims());
        plan.push(
            Launch::Split(rows.words(n) as u32),
            vec![A::Address(io.qfull), A::Address(io.out[2]), A::I64(io.t as i64)],
        )?;
        plan.norm_rope(io, io.out[2], io.gamma[0], rows.norm_rope_shape())?;
        plan.scan(io, io.out[2], rows.words(n), 1)?;
        plan.norm_rope(io, io.iq, io.gamma[2], [4, 128, 512])?;
        plan.scan(io, io.iq, n * 512, 2)
    }
    fn plan_decode_append(&self, plan: &mut ArenaPlan, io: &ArenaIo) -> Result<()> {
        plan.push(
            Launch::DecodeAppend,
            vec![
                A::Address(io.raw),
                A::Address(io.out[4]),
                A::I32(0),
                A::Address(io.gamma[3]),
                A::F32(1e-6),
                A::Address(io.tail),
                A::Address(io.dead),
                A::Address(io.pooled),
                A::Address(self.handle(3, 4)?),
                A::I32(plan.serving.geometry.cells() as i32),
                A::F32(io.theta),
            ],
        )
    }
    fn plan_prompt_append(&self, plan: &mut ArenaPlan, io: &ArenaIo) -> Result<()> {
        let (p, t) = (io.p0 as usize, io.t as i64);
        if p == 0 {
            let (raw, gamma, dead, pooled) = (io.raw, io.gamma[3], io.dead, io.pooled);
            let (raw, gamma, dead, pooled) = (A::Address(raw), A::Address(gamma), A::Address(dead), A::Address(pooled));
            plan.push(Launch::First, vec![raw, gamma, A::F32(1e-6), dead, pooled, A::F32(io.theta)])?;
        }
        self.plan_blocks(plan, io)?;
        plan.push(Launch::Tail, vec![A::Address(io.raw), A::I64(t), A::I64(p as i64), A::Address(io.tail)])
    }
    fn plan_blocks(&self, plan: &mut ArenaPlan, io: &ArenaIo) -> Result<()> {
        let p = io.p0 as usize;
        let end = p + io.t as usize;
        let first = if p <= 3 { 0 } else { (p - 3).div_ceil(4) };
        let hi = if end - 1 >= 3 { Some((end - 4) / 4) } else { None };
        let Some(hi) = hi.filter(|hi| *hi >= first) else {
            return Ok(());
        };
        plan.push(
            Launch::Blocks((hi - first + 1) as u32),
            vec![
                A::Address(io.raw),
                A::I64(io.t as i64),
                A::I64(p as i64),
                A::I32(0),
                A::Address(io.gamma[3]),
                A::F32(1e-6),
                A::Address(io.tail),
                A::Address(io.dead),
                A::Address(io.pooled),
                A::Address(self.handle(3, 4)?),
                A::I64(first as i64),
                A::I64(hi as i64),
                A::F32(io.theta),
            ],
        )
    }
    /// Original prompt selection reuses one 256-row score tile. Every offset is checked against the actual whole
    /// producer allocation.
    fn plan_tiles(&self, plan: &mut ArenaPlan, io: &ArenaIo, fast_select: bool) -> Result<()> {
        let n = io.t as usize;
        let tile_rows = if io.decode { 1 } else { n.min(256) };
        let scores = self.handle(9, tile_rows * max_blocks(plan.serving.geometry) * 4)?;
        for first_row in (0..n).step_by(256) {
            let tile = Tile::new(io, scores, first_row)?;
            self.plan_scores(plan, io, &tile)?;
            if fast_select && !io.decode {
                Self::plan_late_select(plan, io, &tile);
            } else {
                Self::plan_scan_select(plan, io, &tile)?;
            }
        }
        Ok(())
    }
    fn plan_scores(&self, plan: &mut ArenaPlan, io: &ArenaIo, tile: &Tile) -> Result<()> {
        let mb = max_blocks(plan.serving.geometry) as i64;
        let (pooled, dead, iq, steps, scores) = (io.pooled, io.dead, tile.iq, tile.steps, tile.scores);
        let (pooled, dead, iq, steps, scores) =
            (A::Address(pooled), A::Address(dead), A::Address(iq), A::Address(steps), A::Address(scores));
        if io.decode {
            return plan.push(Launch::DecodeScores, vec![pooled, dead, iq, steps, A::I32(1), A::I64(mb), scores]);
        }
        let (count, reach) = (A::I64(tile.count as i64), A::I64(tile.reach as i64));
        let tc = Launch::Tc { t: tile.ct, reach: tile.reach as u32 };
        plan.push(tc, vec![pooled, iq, steps, count, A::I64(mb), reach, scores])?;
        let (iq, steps, scores) = (A::Address(tile.iq), A::Address(tile.steps), A::Address(tile.scores));
        plan.push(Launch::ScoreTail(tile.ct), vec![dead, iq, steps, A::I64(mb), scores])
    }
    /// qsa_late.cu: the same flag over the blocks the tile can hold, and the same ids from coalesced reads.
    fn plan_late_select(plan: &mut ArenaPlan, io: &ArenaIo, tile: &Tile) {
        use crate::ple_batch_ffi::{BatchArg as B, KernelArguments as Args};
        let mb = max_blocks(plan.serving.geometry) as i64;
        let (scores, steps) = (B::Address(tile.scores), B::Address(tile.steps));
        plan.defer(
            (tile.count * tile.reach).div_ceil(256) as u32,
            crate::qsa_late::SCORE_SCAN_FAST,
            256,
            Args::new(vec![
                scores,
                steps,
                B::I32(tile.count as i32),
                B::I64(mb),
                B::I64(tile.reach as i64),
                B::Address(io.status),
                B::U32(4),
            ]),
        );
        let (topk_entry, topk_block) = crate::qsa_late::topk_entry(tile.reach);
        let (scores, steps) = (B::Address(tile.scores), B::Address(tile.steps));
        let args = Args::new(vec![scores, steps, B::I64(mb), B::I64(CAP as i64), B::Address(tile.ids)]);
        plan.defer(tile.ct, topk_entry, topk_block, args);
    }
    fn plan_scan_select(plan: &mut ArenaPlan, io: &ArenaIo, tile: &Tile) -> Result<()> {
        let mb = max_blocks(plan.serving.geometry) as i64;
        let (scores, steps) = (A::Address(tile.scores), A::Address(tile.steps));
        plan.push(
            Launch::ScoreScan((tile.count * max_blocks(plan.serving.geometry)) as u32),
            vec![scores, steps, A::I32(tile.count as i32), A::I64(mb), A::Address(io.status), A::U32(4)],
        )?;
        let (scores, steps) = (A::Address(tile.scores), A::Address(tile.steps));
        let args = vec![scores, steps, A::I64(mb), A::I64(CAP as i64), A::Address(tile.ids)];
        plan.push(Launch::Topk(tile.ct), args)
    }
}

impl Tile {
    fn new(io: &ArenaIo, scores: ffi::BufferHandle, first_row: usize) -> Result<Self> {
        let n = io.t as usize;
        let count = (n - first_row).min(256);
        let ct = count as u32;
        let iq = io.iq.checked_subspan(n * 512 * 4, first_row * 512 * 4, count * 512 * 4)?;
        let steps = io.out[4].checked_subspan(n * 16, first_row * 16, count * 16)?;
        let ids = io.out[3].checked_subspan(n * CAP * 4, first_row * CAP * 4, count * CAP * 4)?;
        let reach = (io.p0 as usize + first_row + count) / 4 + 1;
        Ok(Self { count, ct, iq, steps, ids, reach, scores })
    }
}
