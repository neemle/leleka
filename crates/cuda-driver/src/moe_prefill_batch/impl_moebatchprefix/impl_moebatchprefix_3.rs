//! Moved out of the parent module by STRA-338: impl MoeBatchPrefix (3).

#[allow(unused_imports)]
use super::*;



impl<'lease, 'ctx> MoeBatchPrefix<'lease, 'ctx> {
    /// The combine-only program's single step (`begin_combine`): the same `moe_combine` over the caller-lent
    /// products of a drained window. `route_weights` is the exact `[t][10]` f32 route-weight buffer, `shared` the
    /// exact `[t][2560]` f32 shared output and `sg` the exact `[t]` f32 scalar-gate logits.
    pub fn combine_from(
        &mut self,
        route_weights: &'lease DeviceBuffer<'lease>,
        shared: &'lease DeviceBuffer<'lease>,
        sg: &'lease DeviceBuffer<'lease>,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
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
        let w = self.handle(Role::Weights)?;
        let shared = self.handle(Role::Shared)?;
        let sg = self.handle(Role::Sg)?;
        let dm_h = self.bind(Role::Dm, dm, t * SELECTED * N * F32, false)?;
        let bo_h = self.bind(Role::Bo, bo, t * N * F32, false)?;
        let private = self.batch.slots.as_mut().ok_or(Error::ContextPoisoned)?;
        let slot_h = private.handle.ok_or(Error::ContextPoisoned)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(slot.len() * F32)
            .map_err(|_| Error::HostAllocation)?;
        bytes.extend(slot.iter().flat_map(|v| v.to_le_bytes()));
        private.copy_from_range(0, &bytes)?;
        self.bindings.bind(Role::Slot, slot_h, SLOT_BYTES)?;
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
            route: if drained.refusal.is_none() {
                drained.route
            } else {
                None
            },
        })
    }

    pub(in super::super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let route_bytes = self.tokens * SELECTED * F32;
        let mut fetched_ids = staging(if write_fetch { route_bytes } else { 0 })?;
        let mut fetched_weights = staging(if write_fetch { route_bytes } else { 0 })?;
        if self.commands.len() > 1 {
            let context = self.batch.context;
            let guard = context.enter().inspect_err(|_| {
                self.batch.failed = true;
                context.poisoned.set(true);
            })?;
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
            // Every program kernel and GEMM is on the non-blocking stream: the D2H below is only ordered after them
            // by this completion fence.
            let sync = context.driver.api.synchronize();
            if operation.is_ok() && sync.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && sync.is_ok() && write_fetch {
                let (ids, weights) = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(ids, &mut fetched_ids);
                if operation.is_ok() {
                    operation = context.driver.api.copy_to(weights, &mut fetched_weights);
                }
            }
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.batch.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging owner and every borrowed buffer.
                std::mem::forget((
                    self.commands,
                    self.held,
                    statuses,
                    fetched_ids,
                    fetched_weights,
                ));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain MoE batch drain"));
            }
            combine(combine(operation, sync), pop)?;
        }
        let refusal = match decode_statuses(&statuses, self.checks) {
            Ok(refusal) => refusal,
            Err(error) => {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                return Err(error);
            }
        };
        let route = if write_fetch && refusal.is_none() {
            let ids = words::<i32>(&fetched_ids, i32::from_le_bytes)?;
            let weights = words::<f32>(&fetched_weights, f32::from_le_bytes)?;
            // The scans cover the weights; the ids are integers and must be real experts.
            if ids.iter().any(|id| !(0..EXPERTS as i32).contains(id)) {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                return Err(Error::InvalidDriverValue(
                    "MoE route id outside the expert range",
                ));
            }
            Some(MoeRouteBatch { ids, weights })
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            route,
        })
    }
}
