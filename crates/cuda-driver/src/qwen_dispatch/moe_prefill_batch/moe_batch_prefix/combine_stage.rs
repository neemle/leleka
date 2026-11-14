//! Tail of the MoE batch prefix: the combine-only program and combine body (row-map upload), finish, and the fenced
//! drain that reads the status words and optional route back after one completion fence (failures poison the context).

use super::{
    Context, DeviceBuffer, Drained, EXPERTS, Error, F32, MoeBatchCompletion, MoeBatchPrefix, MoeBatchStage,
    MoeCombineInputs, MoeKernel, MoeRouteBatch, N, Result, Role, SELECTED, SLOT_BYTES, STATUS_BYTES, Step,
    check_slot_map, combine, decode_statuses, ffi, linear, staging, words,
};

impl<'lease, 'ctx> MoeBatchPrefix<'lease, 'ctx> {
    /// The combine-only program's single step (`begin_combine`): the same `moe_combine` over the caller-lent
    /// products of a drained window. `route_weights` is the exact `[t][10]` f32 route-weight buffer, `shared` the
    /// exact `[t][2560]` f32 shared output and `sg` the exact `[t]` f32 scalar-gate logits.
    pub fn combine_from(
        &mut self,
        inputs: MoeCombineInputs<'lease>,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let MoeCombineInputs { route_weights, shared, sg } = inputs;
        let result = (|| {
            if !self.combine_only {
                return Err(Error::InvalidQwenShape);
            }
            self.ready(Step::Combine)?;
            let t = self.tokens;
            self.bind(Role::Weights, route_weights, t * SELECTED * F32, false)?;
            self.bind(Role::Shared, shared, t * N * F32, false)?;
            self.bind(Role::Sg, sg, t * F32, false)?;
            self.combine_body(dm, slot, bo)
        })();
        self.latch(result)
    }
    pub(in super::super) fn combine_body(
        &mut self,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        self.ready(Step::Combine)?;
        let t = self.tokens;
        check_slot_map(slot, t)?;
        let (w, shared, sg) = self.combine_inputs()?;
        let dm_h = self.bind(Role::Dm, dm, t * SELECTED * N * F32, false)?;
        let bo_h = self.bind(Role::Bo, bo, t * N * F32, false)?;
        let slot_h = self.upload_slot_map(slot)?;
        self.push_kernel(
            MoeKernel::Combine,
            linear(t * N)?,
            &[
                ffi::KernelArg::Pointer(dm_h),
                ffi::KernelArg::Pointer(slot_h),
                ffi::KernelArg::Pointer(w),
                ffi::KernelArg::Pointer(shared),
                ffi::KernelArg::Pointer(sg),
                ffi::KernelArg::Pointer(bo_h),
                ffi::KernelArg::I64(t as i64),
            ],
        )?;
        self.scan(MoeBatchStage::Bo, Role::Bo)?;
        self.step = self.step.next();
        Ok(())
    }
    /// The already bound route weights, shared output and scalar-gate logits the combine consumes.
    fn combine_inputs(&self) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        Ok((self.handle(Role::Weights)?, self.handle(Role::Shared)?, self.handle(Role::Sg)?))
    }
    /// Upload the validated row map into the private slot allocation and bind it.
    fn upload_slot_map(&mut self, slot: &[i32]) -> Result<ffi::BufferHandle> {
        let private = self.batch.slots.as_mut().ok_or(Error::ContextPoisoned)?;
        let slot_h = private.handle.ok_or(Error::ContextPoisoned)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(slot.len() * F32).map_err(|_| Error::HostAllocation)?;
        bytes.extend(slot.iter().flat_map(|v| v.to_le_bytes()));
        private.copy_from_range(0, &bytes)?;
        self.bindings.bind(Role::Slot, slot_h, SLOT_BYTES)?;
        Ok(slot_h)
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats a later admission error; an
    /// admission error with a clean prefix is the returned error. No route is returned on numerical refusal.
    pub fn finish(mut self) -> Result<MoeBatchCompletion> {
        // `Combine` is optional: a window that ran through the scalar gate is complete.
        // The combine-only program is complete exactly when its single combine step ran, and fetches no route.
        let complete = if self.combine_only {
            self.step == Step::Done
        } else {
            matches!(self.step, Step::Combine | Step::Done) && self.fetch.is_some()
        };
        if !complete && self.refusal.is_none() {
            self.refusal = Some(Error::InvalidQwenShape);
        }
        let fetch = complete && !self.combine_only;
        let drained = self.drain(fetch)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(MoeBatchCompletion {
            refusal: drained.refusal,
            route: if drained.refusal.is_none() { drained.route } else { None },
        })
    }

    pub(in super::super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut host = DrainStaging::new(self.tokens, fetch && self.refusal.is_none())?;
        if self.commands.len() > 1 {
            self.run_commands(status, &mut host)?;
        }
        let refusal = self.decode_refusal(&host.statuses)?;
        let route = if host.write_fetch && refusal.is_none() { Some(self.checked_route(&host)?) } else { None };
        Ok(Drained { refusal, deferred: self.refusal, route })
    }
    /// Run the whole program, then read the status words (and the route when asked) back after one completion fence.
    fn run_commands(&mut self, status: ffi::BufferHandle, host: &mut DrainStaging) -> Result<()> {
        let context = self.batch.context;
        let guard = context.enter().inspect_err(|_| {
            self.batch.failed = true;
            context.poisoned.set(true);
        })?;
        let operation = self.launch_program(context);
        // Every program kernel and GEMM is on the non-blocking stream: the D2H below is only ordered after them
        // by this completion fence.
        let sync = context.driver.api.synchronize();
        let operation =
            if operation.is_ok() && sync.is_ok() { self.read_back(context, status, host)? } else { operation };
        let pop = guard.finish();
        self.settle_drain(host, [operation, sync, pop])
    }
    fn launch_program(&mut self, context: &Context<'_>) -> Result<()> {
        // The caller's inputs arrived by synchronous pageable H2D, which may return after host staging only. The
        // program runs on the adapter's dedicated NON-BLOCKING stream, which the legacy default stream does not
        // order against: one real context synchronization separates them.
        let mut operation = context.driver.api.synchronize();
        if operation.is_ok() {
            for command in &mut self.commands {
                operation = command.launch(context);
                if operation.is_err() {
                    break;
                }
            }
        }
        operation
    }
    /// D2H of the status words and, when fetching, the route ids and weights; only after a clean fence.
    fn read_back(
        &self,
        context: &Context<'_>,
        status: ffi::BufferHandle,
        host: &mut DrainStaging,
    ) -> Result<Result<()>> {
        let mut operation = context.driver.api.copy_to(status, &mut host.statuses);
        if operation.is_ok() && host.write_fetch {
            let (ids, weights) = self.fetch.ok_or(Error::InvalidQwenShape)?;
            operation = context.driver.api.copy_to(ids, &mut host.ids);
            if operation.is_ok() {
                operation = context.driver.api.copy_to(weights, &mut host.weights);
            }
        }
        Ok(operation)
    }
    fn settle_drain(&mut self, host: &mut DrainStaging, [operation, sync, pop]: [Result<()>; 3]) -> Result<()> {
        let context = self.batch.context;
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.batch.failed = true;
            context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            // Completion is uncertain: retain every actual argument/staging owner and every borrowed buffer.
            std::mem::forget((
                std::mem::take(&mut self.commands),
                std::mem::take(&mut self.held),
                std::mem::take(&mut host.statuses),
                std::mem::take(&mut host.ids),
                std::mem::take(&mut host.weights),
            ));
            return combine(combine(operation, sync), pop).map(|()| unreachable!("uncertain MoE batch drain"));
        }
        combine(combine(operation, sync), pop)
    }
    fn decode_refusal(&mut self, statuses: &[u8]) -> Result<Option<MoeBatchStage>> {
        match decode_statuses(statuses, self.checks) {
            Ok(refusal) => Ok(refusal),
            Err(error) => {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                Err(error)
            }
        }
    }
    fn checked_route(&mut self, host: &DrainStaging) -> Result<MoeRouteBatch> {
        let ids = words::<i32>(&host.ids, i32::from_le_bytes)?;
        let weights = words::<f32>(&host.weights, f32::from_le_bytes)?;
        // The scans cover the weights; the ids are integers and must be real experts.
        if ids.iter().any(|id| !(0..EXPERTS as i32).contains(id)) {
            self.batch.failed = true;
            self.batch.context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("MoE route id outside the expert range"));
        }
        Ok(MoeRouteBatch { ids, weights })
    }
}
/// Owned host staging of one drain: the status words and, when the route is fetched, its ids and weights.
struct DrainStaging {
    statuses: Vec<u8>,
    ids: Vec<u8>,
    weights: Vec<u8>,
    write_fetch: bool,
}
impl DrainStaging {
    fn new(tokens: usize, write_fetch: bool) -> Result<Self> {
        let statuses = staging(STATUS_BYTES)?;
        let route_bytes = tokens * SELECTED * F32;
        let ids = staging(if write_fetch { route_bytes } else { 0 })?;
        let weights = staging(if write_fetch { route_bytes } else { 0 })?;
        Ok(Self { statuses, ids, weights, write_fetch })
    }
}
