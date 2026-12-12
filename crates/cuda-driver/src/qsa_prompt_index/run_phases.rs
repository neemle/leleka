//! STRA-338 size: the phases of `QsaPromptIndexWorkspace::run`, extracted without reordering any call.

use super::run_launches::{push_norm_rope, push_scan};
use super::{
    A, Arguments, CAP, Error, IndexProgramSpans, Launch, NativeBatchWorkspace, QsaChunkRows, QsaIndexPrior,
    QsaPromptIndexWorkspace, Result, encode, ffi,
};
use super::query_rows::QueryRows;
use crate::ple_batch_ffi::Blas;
use leleka_cuda_model::serving_context::ServingContext;

pub(super) type Commands = Vec<(Launch, Arguments)>;

/// Handles and scalars every launch of one `run` shares.
pub(super) struct RunPlan {
    pub(super) t: u32,
    pub(super) p0: u32,
    pub(super) decode: bool,
    pub(super) raw: ffi::BufferHandle,
    pub(super) k: ffi::BufferHandle,
    pub(super) iq: ffi::BufferHandle,
    pub(super) pooled: ffi::BufferHandle,
    pub(super) tail: ffi::BufferHandle,
    pub(super) dead: ffi::BufferHandle,
    pub(super) status: ffi::BufferHandle,
    pub(super) positions: Option<ffi::BufferHandle>,
    pub(super) theta: f32,
    /// The serving context of the Context the run is built for (launch geometry and RoPE constants).
    pub(super) serving: ServingContext,
}

#[derive(Default)]
/// Host memory the asynchronous copies and launches read; leaked on failure while they may still be in flight.
pub(super) struct HostStaging {
    pub(super) commands: Commands,
    pub(super) steps: Vec<u8>,
    pub(super) zero: Vec<u8>,
    pub(super) flags: Vec<u8>,
    /// K and V bytes copied to the output buffers; absent when the caller already wrote them.
    pub(super) kv: Option<[Vec<u8>; 2]>,
    pub(super) decode_positions: Vec<u8>,
}

/// Everything `run` stages before it builds the launches.
pub(super) struct Prepared {
    pub(super) plan: RunPlan,
    pub(super) commands: Commands,
    pub(super) steps: Vec<u8>,
    pub(super) decode_positions: Vec<u8>,
}

impl HostStaging {
    pub(super) fn new(prepared: Prepared, kv: Option<[Vec<u8>; 2]>) -> (Self, RunPlan) {
        let Prepared { plan, commands, steps, decode_positions } = prepared;
        (Self { commands, steps, zero: vec![0u8; 64], flags: vec![0u8; 64], kv, decode_positions }, plan)
    }
}

pub(super) fn push_launch(
    commands: &mut Commands,
    serving: &ServingContext,
    shape: Launch,
    args: Vec<A>,
) -> Result<()> {
    commands.push((shape, Arguments::for_launch(serving, shape, args)?));
    Ok(())
}

pub(super) fn run_theta() -> Result<f32> {
    let theta = crate::qsa_index_ffi::theta();
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Error::InvalidDriverValue("QSA theta"));
    }
    Ok(theta)
}

pub(super) fn step_bytes(p: usize, n: usize) -> Result<Vec<u8>> {
    let mut steps = Vec::new();
    steps.try_reserve_exact(n * 16).map_err(|_| Error::HostAllocation)?;
    for row in 0..n {
        let pos = p + row;
        for x in [pos, pos + 1, (pos + 1) / 4, (pos + 1).min(CAP)] {
            steps.extend((x as i32).to_le_bytes());
        }
    }
    Ok(steps)
}

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    /// Uploads the prior image at the position of `rows`, then their raw scores, full query and index query.
    pub(super) fn upload_run_inputs(&mut self, prior: QsaIndexPrior<'_>, rows: &QsaChunkRows<'_>) -> Result<()> {
        self.upload_run_state(rows.first_position as usize, prior.pooled, prior.tail, prior.dead)?;
        for (i, x) in [(4, rows.raw_scores), (7, rows.full_query), (8, rows.index_query)] {
            self.upload(i, x)?;
        }
        Ok(())
    }

    pub(super) fn upload_run_state(&mut self, p: usize, pooled: &[f32], tail: &[f32], dead: &[f32]) -> Result<()> {
        if !pooled.is_empty() {
            self.upload(0, pooled)?;
        }
        // The current spare is genuine prior state even when this batch completes no block.
        let spare = encode(dead)?;
        let result = self.buffers[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(p / 4 * 128 * 4, &spare);
        if result.is_err() {
            self.failed = true;
        }
        result?;
        self.upload(1, tail)?;
        self.upload(2, dead)
    }

    /// Builds the step bytes, launch list and plan of one run; `given` carries caller-provided raw and
    /// index-query handles (the arena path), else the workspace's own spans are used.
    pub(super) fn prepare_run(
        &self,
        (p0, t, decode): (u32, u32, bool),
        given: Option<(ffi::BufferHandle, ffi::BufferHandle)>,
        out0: ffi::BufferHandle,
    ) -> Result<Prepared> {
        let n = t as usize;
        let steps = step_bytes(p0 as usize, n)?;
        let status = self.handle(10, 64)?;
        let mut commands: Commands = Vec::new();
        commands.try_reserve_exact(32 + 4 * n.div_ceil(256)).map_err(|_| Error::HostAllocation)?;
        let theta = run_theta()?;
        let (decode_positions, positions) = if decode {
            let (words, span) = self.decode_position_words(p0, n)?;
            (words, Some(span))
        } else {
            (Vec::new(), None)
        };
        let shape = (t, p0, decode);
        let plan = match given {
            None => self.run_plan(shape, out0, status, (positions, theta))?,
            Some((raw, iq)) => self.arena_plan(shape, (raw, iq, out0), status, (positions, theta))?,
        };
        Ok(Prepared { plan, commands, steps, decode_positions })
    }

    /// The 24 per-head position words of a decode step and their device span.
    pub(super) fn decode_position_words(&self, p0: u32, n: usize) -> Result<(Vec<u8>, ffi::BufferHandle)> {
        let mut decode_positions = Vec::new();
        decode_positions.try_reserve_exact(24 * 4).map_err(|_| Error::HostAllocation)?;
        for _ in 0..24 {
            decode_positions.extend((p0 as i32).to_le_bytes());
        }
        let b = self.buffers[4].as_ref().ok_or(Error::ContextPoisoned)?;
        let full = self.handle(4, self.sizes[4])?;
        let h = full.checked_subspan(b.len(), self.sizes[4] - 24 * 4, 24 * 4)?;
        h.validate_projection_extent(24 * 4, 4)?;
        if h.overlaps(24 * 4, self.handle(4, n * 128 * 4)?, n * 128 * 4) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((decode_positions, h))
    }

    pub(super) fn run_plan(
        &self,
        (t, p0, decode): (u32, u32, bool),
        k: ffi::BufferHandle,
        status: ffi::BufferHandle,
        (positions, theta): (Option<ffi::BufferHandle>, f32),
    ) -> Result<RunPlan> {
        let n = t as usize;
        let raw = self.handle(4, n * 128 * 4)?;
        let iq = self.handle(8, n * 512 * 4)?;
        self.arena_plan((t, p0, decode), (raw, iq, k), status, (positions, theta))
    }

    /// The plan over caller-provided raw and index-query handles.
    pub(super) fn arena_plan(
        &self,
        (t, p0, decode): (u32, u32, bool),
        (raw, iq, k): (ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle),
        status: ffi::BufferHandle,
        (positions, theta): (Option<ffi::BufferHandle>, f32),
    ) -> Result<RunPlan> {
        Ok(RunPlan {
            t,
            p0,
            decode,
            raw,
            k,
            iq,
            pooled: self.handle(0, self.sizes[0])?,
            tail: self.handle(1, self.sizes[1])?,
            dead: self.handle(2, self.sizes[2])?,
            status,
            positions,
            theta,
            serving: *self.context.serving(),
        })
    }

    pub(super) fn push_run_commands(
        &self,
        commands: &mut Commands,
        plan: &RunPlan,
        qfull: Option<ffi::BufferHandle>,
        spans: IndexProgramSpans,
    ) -> Result<()> {
        let IndexProgramSpans { norm_weights: gamma, outputs: out } = spans;
        let n = plan.t as usize;
        push_norm_rope(commands, plan, (plan.k, gamma[1]), (2, 256, 512))?;
        push_scan(commands, plan, plan.k, n * 512, 0)?;
        let qfull = match qfull {
            Some(handle) => handle,
            None => self.handle(7, n * 12288 * 4)?,
        };
        let split = vec![A::Address(qfull), A::Address(out[2]), A::I64(plan.t as i64)];
        let rows = QueryRows::of(plan.serving.kernel_set.geometry.dims());
        push_launch(commands, &plan.serving, Launch::Split(rows.words(n) as u32), split)?;
        let [heads, head_dim, stride] = rows.norm_rope_shape();
        push_norm_rope(commands, plan, (out[2], gamma[0]), (heads as u32, head_dim as i32, stride))?;
        push_scan(commands, plan, out[2], rows.words(n), 1)?;
        push_norm_rope(commands, plan, (plan.iq, gamma[2]), (4, 128, 512))?;
        push_scan(commands, plan, plan.iq, n * 512, 2)?;
        self.push_pool_scores_round(commands, plan, gamma[3], out)
    }

    fn push_pool_scores_round(
        &self,
        commands: &mut Commands,
        plan: &RunPlan,
        gamma: ffi::BufferHandle,
        out: [ffi::BufferHandle; 5],
    ) -> Result<()> {
        let n = plan.t as usize;
        self.push_pool(commands, plan, gamma, out[4])?;
        self.push_scores(commands, plan, out)?;
        push_launch(
            commands,
            &plan.serving,
            Launch::Round((n * 128) as u32),
            vec![A::Address(plan.raw), A::I64((n * 128) as i64)],
        )?;
        push_scan(commands, plan, plan.raw, n * 128, 5)
    }

    /// Copies the staged host bytes up and launches every command on the shared stream.
    pub(super) fn submit_run(
        &self,
        blas: &Blas,
        plan: &RunPlan,
        out: [ffi::BufferHandle; 5],
        host: &mut HostStaging,
    ) -> Result<()> {
        self.copy_run_inputs(plan, out, host)?;
        // Pageable uploads/status have a real dependency before the nonblocking shared stream.
        self.context.driver.api.synchronize()?;
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        for (shape, args) in &mut host.commands {
            module.launch(*shape, blas.stream(), args)?;
        }
        Ok(())
    }

    fn copy_run_inputs(&self, plan: &RunPlan, out: [ffi::BufferHandle; 5], host: &HostStaging) -> Result<()> {
        let api = &self.context.driver.api;
        api.copy_from(plan.status, &host.zero)?;
        api.copy_from(out[4], &host.steps)?;
        if let Some([k_bytes, v_bytes]) = &host.kv {
            api.copy_from(out[0], k_bytes)?;
            api.copy_from(out[1], v_bytes)?;
        }
        if let Some(positions) = plan.positions {
            api.copy_from(positions, &host.decode_positions)?;
        }
        Ok(())
    }

    /// Marks the workspace, the batch workspace and the context failed after a device error.
    pub(super) fn fail_run(&mut self, ws: &mut NativeBatchWorkspace<'ctx>) {
        self.failed = true;
        ws.mark_failed();
        self.context.poison();
        self.context.retain_driver();
    }

    pub(super) fn check_run_flags(&mut self, flags: &[u8]) -> Result<()> {
        for flag in flags.as_chunks::<4>().0 {
            if u32::from_le_bytes(*flag) > 1 {
                self.failed = true;
                return Err(Error::InvalidDriverValue("QSA finite status"));
            }
        }
        if flags[24..].iter().any(|x| *x != 0) {
            self.failed = true;
            return Err(Error::InvalidDriverValue("QSA unused status"));
        }
        if flags[..24].iter().any(|x| *x != 0) {
            if crate::driver_errors_traced() {
                eprintln!("DBG qsa prompt index non-finite status words (non-resident run): {:?}", &flags[..24]);
            }
            return Err(Error::NonFiniteMmqOutput("QSA prompt normalized/index/scores"));
        }
        Ok(())
    }

    pub(super) fn check_selected_ids(&mut self, ids_handle: ffi::BufferHandle, p: usize, n: usize) -> Result<()> {
        let ids = self.read(ids_handle, n * CAP * 4)?;
        for row in 0..n {
            let width = (p + row + 1).min(CAP);
            let mut last = None;
            for i in 0..width {
                let at = (row * CAP + i) * 4;
                let id = i32::from_le_bytes(ids[at..at + 4].try_into().map_err(|_| Error::InvalidSize)?);
                if id < 0 || id as usize > p + row || last.is_some_and(|old| old >= id) {
                    return Err(Error::InvalidDriverValue("QSA selected IDs"));
                }
                last = Some(id);
            }
        }
        Ok(())
    }
}
