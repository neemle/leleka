//! Resident-arena run of the QSA prompt index program: uploads step words and positions, submits the recorded plan
//! (with the late kernels when due) on the batch stream, and checks the status words.

use super::{
    ArenaCall, ArenaIo, ArenaPlan, ArenaRows, CAP, CurrentGuard, Error, IndexProgramSpans, LateQueue,
    NativeBatchWorkspace, QsaPromptIndexWorkspace, Result, combine, launch_label,
};
use crate::ple_batch_ffi::LinearLaunch;

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    /// Runs the index program over device rows already in the arena (`is_decode`: the T1 decode step).
    pub(in super::super) fn run_resident_arena(
        &mut self,
        rows: ArenaRows,
        spans: IndexProgramSpans,
        ws: &mut NativeBatchWorkspace<'ctx>,
        is_decode: bool,
    ) -> Result<()> {
        let call = ArenaCall {
            p0: rows.first_position,
            t: rows.row_count,
            raw: rows.raw_scores,
            qfull: rows.full_query,
            iq: rows.index_query,
            gamma: spans.norm_weights,
            out: spans.outputs,
            decode: is_decode,
        };
        self.run_arena(call, ws)
    }
    fn run_arena(&mut self, call: ArenaCall, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<()> {
        let n = call.t as usize;
        let steps = Self::arena_steps(call.p0 as usize, n)?;
        let status = self.handle(10, 64)?;
        let mut plan = ArenaPlan::new(n, *self.context.serving())?;
        let fast_select = !call.decode && crate::qsa_late::usable(self.context);
        let (io, decode_positions) = self.arena_io(call, status)?;
        self.plan_arena(&mut plan, &io, fast_select)?;
        self.submit_arena(ws, plan, &io, (steps, decode_positions))
    }
    /// Runs the recorded program on the batch stream and checks its status words.
    fn submit_arena(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        mut plan: ArenaPlan,
        io: &ArenaIo,
        host: (Vec<u8>, Vec<u8>),
    ) -> Result<()> {
        let (steps, decode_positions) = host;
        let zero = vec![0u8; 64];
        let mut flags = vec![0u8; 64];
        let context = self.context;
        let guard = self.enter_arena(ws)?;
        let blas = ws.blas()?;
        let operation = self.launch_arena(blas, &mut plan, io, [&zero, &steps, &decode_positions]);
        let sync = blas.synchronize();
        let read = if sync.is_ok() { context.driver.api.copy_to(io.status, &mut flags) } else { Ok(()) };
        let pop = guard.finish();
        let result = combine(combine(combine(operation, sync), read), pop);
        if result.is_err() {
            self.fail_arena(ws);
            std::mem::forget((plan.commands, steps, zero, flags, decode_positions));
            return result;
        }
        self.check_arena_flags(&flags)
    }
    /// The step words of every row: position, position + 1, block of the next position, and the capped length.
    fn arena_steps(p: usize, n: usize) -> Result<Vec<u8>> {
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
    fn enter_arena(&mut self, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<CurrentGuard<'ctx, 'ctx>> {
        let context = self.context;
        match context.enter() {
            Ok(guard) => Ok(guard),
            Err(error) => {
                self.fail_arena(ws);
                Err(error)
            }
        }
    }
    fn fail_arena(&mut self, ws: &mut NativeBatchWorkspace<'ctx>) {
        self.failed = true;
        ws.mark_failed();
        self.context.poison();
        self.context.retain_driver();
    }
    fn check_arena_flags(&mut self, flags: &[u8]) -> Result<()> {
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
                eprintln!("DBG qsa prompt index non-finite status words (resident arena): {:?}", &flags[..24]);
            }
            return Err(Error::NonFiniteMmqOutput("QSA prompt normalized/index/scores"));
        }
        Ok(())
    }
    /// Uploads the status, step words and decode positions, then submits the plan on the batch stream.
    fn launch_arena(
        &mut self,
        blas: &crate::ple_batch_ffi::Blas,
        plan: &mut ArenaPlan,
        io: &ArenaIo,
        uploads: [&[u8]; 3],
    ) -> Result<()> {
        self.upload_arena(io, uploads)?;
        // LELEKA_PREFILL_PROFILE_SYNC: every launch drained on its own and charged to its kind (qsa-index#kind)
        let timed = crate::command_profile::enabled();
        self.ensure_late(!plan.late.is_empty())?;
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut late = LateQueue { launches: &mut plan.late, next: 0 };
        for (i, (shape, args)) in plan.commands.iter_mut().enumerate() {
            self.run_late(blas, &mut late, i, timed)?;
            // Measurement timer, not decision logic (instant-now exception in architecture.json).
            let started = std::time::Instant::now();
            module.launch(*shape, blas.stream(), args)?;
            if timed {
                blas.synchronize()?;
                let (i, l) = launch_label(shape);
                crate::command_profile::add("qsa-index", i, l, started.elapsed());
            }
        }
        self.run_late(blas, &mut late, usize::MAX, timed)
    }
    fn upload_arena(&self, io: &ArenaIo, uploads: [&[u8]; 3]) -> Result<()> {
        let [zero, steps, decode_positions] = uploads;
        let api = &self.context.driver.api;
        api.copy_from(io.status, zero)?;
        api.copy_from(io.out[4], steps)?;
        if let Some(positions) = io.positions {
            api.copy_from(positions, decode_positions)?;
        }
        // Pageable uploads/status have a real dependency before the nonblocking shared stream.
        api.synchronize()
    }
    fn ensure_late(&mut self, wanted: bool) -> Result<()> {
        if wanted && self.late.is_none() {
            self.late = Some(crate::ple_batch_ffi::KernelModule::load(crate::qsa_late::PTX, crate::qsa_late::ENTRIES)?);
        }
        Ok(())
    }
    /// Launches the `qsa_late.cu` kernels that are due before command `upto`.
    fn run_late(
        &self,
        blas: &crate::ple_batch_ffi::Blas,
        late: &mut LateQueue<'_>,
        upto: usize,
        timed: bool,
    ) -> Result<()> {
        while late.next < late.launches.len() && late.launches[late.next].0 <= upto {
            let started = std::time::Instant::now();
            let (_, grid, entry, block, args) = &mut late.launches[late.next];
            self.late.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                *entry,
                LinearLaunch::new(*grid, *block, blas.stream()),
                args,
            )?;
            if timed {
                blas.synchronize()?;
                let topk = *entry != crate::qsa_late::SCORE_SCAN_FAST;
                let label = late_label(*entry, topk);
                crate::command_profile::add("qsa-index", if topk { 22 } else { 21 }, label, started.elapsed());
            }
            late.next += 1;
        }
        Ok(())
    }
}

fn late_label(entry: usize, topk: bool) -> &'static str {
    if entry == crate::qsa_late::TOPK_WIDE {
        "topk (wide)"
    } else if topk {
        "topk (fast)"
    } else {
        "score scan (fast)"
    }
}
