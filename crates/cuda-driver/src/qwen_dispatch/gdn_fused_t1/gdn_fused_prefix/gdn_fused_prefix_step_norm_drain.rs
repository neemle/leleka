//! Second half of the fused GDN T1 program: the step-norm kernel, the request for the candidate state/history, and
//! finish, which drains the whole prefix in one fence (statuses and candidate read back, failures poison the context).

use super::{
    DeviceBuffer, Drained, Error, F32, FusedKernel, GDN_FUSED_T1_STATE_BYTES, GdnFusedCompletion, GdnFusedPrefix,
    GdnFusedStage, GdnStream, HISTORY_WORDS, HV, Result, Role, S, STATUS_BYTES, Step, combine, decode_statuses, ffi,
    staging, words,
};

impl<'lease, 'ctx> GdnFusedPrefix<'lease, 'ctx> {
    /// `fused_gdn_step_norm`: the in-place state update, readout and per-head norm / ssm_norm / sigmoid(z) gate.
    /// `gamma` is the f32 `[128]` ssm_norm weight; `y` receives the f32 `[6144]` normalized readout. Scans `y` then
    /// the whole updated state.
    pub fn step_norm(
        &mut self,
        gamma: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
        epsilon: f32,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Norm)?;
            let handles = self.step_norm_handles(gamma, y)?;
            self.push_step_norm(handles, epsilon)?;
            self.scan(GdnFusedStage::Y, Role::Y)?;
            self.scan(GdnFusedStage::State, Role::NextState)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// The retained state, H, gate, beta and Z handles, then the bound gamma and Y: `[state, h, gate, beta, z, gamma,
    /// y]`.
    fn step_norm_handles(
        &mut self,
        gamma: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
    ) -> Result<[ffi::BufferHandle; 7]> {
        let state = self.handle(Role::NextState)?;
        let h = self.handle(Role::H)?;
        let gate = self.handle(Role::Gate)?;
        let beta = self.handle(Role::Beta)?;
        let z = self.handle(Role::Z)?;
        let gamma_h = self.bind(Role::Gamma, gamma, S * F32)?;
        let y_h = self.bind(Role::Y, y, GdnFusedStage::Y.bytes())?;
        Ok([state, h, gate, beta, z, gamma_h, y_h])
    }
    fn push_step_norm(
        &mut self,
        [state, h, gate, beta, z, gamma_h, y_h]: [ffi::BufferHandle; 7],
        epsilon: f32,
    ) -> Result<()> {
        self.push(
            FusedKernel::StepNorm,
            ([HV as u32, 1, 1], [S as u32, 4, 1]),
            &[
                ffi::KernelArg::Pointer(state),
                ffi::KernelArg::Pointer(h),
                ffi::KernelArg::Pointer(gate),
                ffi::KernelArg::Pointer(beta),
                ffi::KernelArg::Pointer(z),
                ffi::KernelArg::Pointer(gamma_h),
                ffi::KernelArg::F32(epsilon),
                ffi::KernelArg::Pointer(y_h),
            ],
        )
    }
    /// Ask for the candidate state and history on the host after a clean complete drain.
    pub fn fetch_candidate(&mut self) -> Result<()> {
        let result = (|| {
            self.ready(Step::Fetch)?;
            let state = self.handle(Role::NextState)?;
            let history = self.handle(Role::NextHistory)?;
            self.fetch = Some((state, history));
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats a later admission error; an
    /// admission error with a clean prefix is the returned error. No candidate is returned on numerical refusal.
    pub fn finish(mut self) -> Result<GdnFusedCompletion> {
        let complete = self.step == Step::Done && self.fetch.is_some();
        if !complete && self.refusal.is_none() {
            self.refusal = Some(Error::InvalidQwenShape);
        }
        let drained = self.drain(complete)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(GdnFusedCompletion {
            refusal: drained.refusal,
            fetched: if drained.refusal.is_none() { drained.fetched } else { None },
        })
    }

    pub(in super::super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let DrainBuffers { status, mut statuses, mut fetched_state, mut fetched_history, write_fetch } =
            self.drain_buffers(fetch)?;
        if self.commands.len() > 1 {
            let fetched = (&mut fetched_state[..], &mut fetched_history[..]);
            let fenced = self.fenced(status, &mut statuses, fetched, write_fetch)?;
            if fenced.uncertain {
                // Completion is uncertain: retain every actual argument/staging owner (see `Fenced`).
                std::mem::forget((self.commands, self.held, statuses, fetched_state, fetched_history));
                return fenced.outcome.map(|()| unreachable!("uncertain fused GDN T1 drain"));
            }
            fenced.outcome?;
        }
        let refusal = self.decoded_refusal(&statuses)?;
        let fetched = fetched_candidate(write_fetch, refusal.is_none(), [&fetched_state, &fetched_history])?;
        Ok(Drained { refusal, deferred: self.refusal, fetched })
    }
    /// The status handle and the host staging of one drain.
    fn drain_buffers(&self, fetch: bool) -> Result<DrainBuffers> {
        let status = self.batch.status_handle()?;
        let statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let fetched_state = staging(if write_fetch { GDN_FUSED_T1_STATE_BYTES } else { 0 })?;
        let fetched_history = staging(if write_fetch { HISTORY_WORDS * F32 } else { 0 })?;
        Ok(DrainBuffers { status, statuses, fetched_state, fetched_history, write_fetch })
    }
    /// Decodes the status words; an undecodable readback latches the batch and poisons the context.
    fn decoded_refusal(&mut self, statuses: &[u8]) -> Result<Option<GdnFusedStage>> {
        match decode_statuses(statuses, self.checks) {
            Ok(refusal) => Ok(refusal),
            Err(error) => {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                Err(error)
            }
        }
    }
    /// Runs the commands on the default stream under one context entry, reads the status words (and the candidate
    /// state and history) back and synchronizes.
    ///
    /// The caller's inputs may have arrived by synchronous pageable H2D (candidate history/state seeds), which can
    /// return after host staging only: one real context synchronization precedes the first launch. Every kernel ran
    /// on the default stream; the D2H is ordered after them by the completion fence.
    fn fenced(
        &mut self,
        status: ffi::BufferHandle,
        statuses: &mut [u8],
        fetched: (&mut [u8], &mut [u8]),
        write_fetch: bool,
    ) -> Result<Fenced> {
        let context = self.batch.context;
        let guard = context.enter().inspect_err(|_| {
            self.batch.failed = true;
            context.poisoned.set(true);
        })?;
        let mut operation = self.launch_all();
        let api = &context.driver.api;
        let sync = api.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = api.copy_to(status, statuses);
        }
        if operation.is_ok() && sync.is_ok() && write_fetch {
            let (state, history) = self.fetch.ok_or(Error::InvalidQwenShape)?;
            operation = api.copy_to(state, fetched.0);
            if operation.is_ok() {
                operation = api.copy_to(history, fetched.1);
            }
        }
        let pop = guard.finish();
        Ok(self.settle([operation, sync, pop]))
    }
    /// One real context synchronization, then (when it succeeded) the commands in order.
    fn launch_all(&mut self) -> Result<()> {
        let operation = self.batch.context.driver.api.synchronize();
        if operation.is_ok() { self.launch_commands() } else { operation }
    }
    /// Launches the commands in order on the default stream until one fails.
    fn launch_commands(&mut self) -> Result<()> {
        let stream = GdnStream::default_stream();
        let api = &self.batch.context.driver.api;
        let mut operation = Ok(());
        for command in &mut self.commands {
            let geometry = crate::GdnGeometry { grid: command.grid, block: command.block };
            operation = api.launch_gdn_native(command.function, stream, geometry, &mut command.args);
            if operation.is_err() {
                break;
            }
        }
        operation
    }
    /// Latches the batch and poisons the context on any failure; a failed fence or pop leaves completion uncertain.
    fn settle(&mut self, [operation, sync, pop]: [Result<()>; 3]) -> Fenced {
        let failed = operation.is_err() || sync.is_err() || pop.is_err();
        let uncertain = sync.is_err() || pop.is_err();
        let outcome = combine(combine(operation, sync), pop);
        if failed {
            self.batch.failed = true;
            self.batch.context.poisoned.set(true);
        }
        Fenced { outcome, uncertain }
    }
}

/// The status handle and the host staging of one drain.
struct DrainBuffers {
    status: ffi::BufferHandle,
    statuses: Vec<u8>,
    fetched_state: Vec<u8>,
    fetched_history: Vec<u8>,
    write_fetch: bool,
}

/// The candidate words, when they were fetched and no stage refused; `staged` holds the state and history bytes.
fn fetched_candidate(
    write_fetch: bool,
    no_refusal: bool,
    staged: [&[u8]; 2],
) -> Result<Option<(Box<[f32]>, Box<[f32]>)>> {
    (write_fetch && no_refusal).then(|| candidate_words(staged[0], staged[1])).transpose()
}

/// The candidate state and history as words, in the order fetched.
fn candidate_words(state: &[u8], history: &[u8]) -> Result<(Box<[f32]>, Box<[f32]>)> {
    Ok((words::<f32>(state, f32::from_le_bytes)?, words::<f32>(history, f32::from_le_bytes)?))
}

/// The result of one fenced drain: the combined outcome and whether completion is uncertain. When it is, the caller
/// retains every actual argument/staging owner; the borrowed buffers are kept alive by the poisoned context (it
/// refuses to enter, so their frees leak instead of racing the device).
struct Fenced {
    outcome: Result<()>,
    uncertain: bool,
}
