//! Moved out of the parent module by STRA-338: impl GdnChunkDevice.

#[allow(unused_imports)]
use super::*;

impl<'ctx> GdnChunkDevice<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding,
        current: &Context<'_>,
        cache: &DenseWeightCache<'ctx>,
        start: GdnChunkStart,
    ) -> Result<Self> {
        let context = cache.retained_context(binding, current)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        start.validate_binding(&binding.identity())?;
        validate_values(start.prior().values(), STATE_ELEMENTS)?;
        validate_values(start.prior().history(), HISTORY_ELEMENTS)?;
        preflight_budget(
            context.budget_bytes(),
            context.allocated_bytes().checked_add(CHUNK_DEVICE_CHARGE).ok_or(Error::Overflow)?,
        )?;
        let mut owner = Self {
            context,
            failed,
            start,
            state: None,
            next: None,
            guard: None,
            history: None,
            cursor: 0,
            inflight: false,
            valid: true,
            verification: None,
            verified_rows: Vec::new(),
            initial: None,
            queue: None,
            queue_enabled: false,
        };
        let operation = (|| {
            let mut history = Vec::new();
            history.try_reserve_exact(HISTORY_ELEMENTS).map_err(|_| Error::InputAllocation)?;
            history.extend_from_slice(owner.start.prior().history());
            owner.history = Some(history.into_boxed_slice());
            // One canonical upload per layer/chunk, even on an old mirror hit.
            // No position-only key or intermediate host state is manufactured.
            // LELEKA_PREFILL_GDN_MIRROR=0: always upload the canonical host values (the A/B arm)
            let resident = if mirror_reuse_enabled() {
                cache
                    .gdn_mirror(binding, owner.start.prior().layer().get(), context)?
                    .take_resident_for(owner.start.prior(), cache)?
            } else {
                None
            };
            owner.state = Some(match resident {
                Some(buffer) => buffer,
                None => upload(context, owner.start.prior().values())?,
            });
            owner.next = Some(cache.take_gdn_scratch(context, STATE_ELEMENTS * 4)?);
            owner.guard = Some(cache.take_gdn_guard(binding, context)?);
            Ok(())
        })();
        if let Err(primary) = operation {
            owner.note(primary);
            let _ = owner.cleanup();
            return Err(primary);
        }
        Ok(owner)
    }
    pub(in crate::qwen_forward) fn new_verification(
        binding: &ModelBinding,
        current: &Context<'_>,
        cache: &DenseWeightCache<'ctx>,
        start: GdnChunkStart,
        lease: Rc<super::super::super::verification::ActiveLease>,
    ) -> Result<Self> {
        let context = cache.retained_context(binding, current)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let workspace = cache.gdn_verification_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        validate_values(start.prior().history(), HISTORY_ELEMENTS)?;
        let mut history = Vec::new();
        history.try_reserve_exact(HISTORY_ELEMENTS).map_err(|_| Error::InputAllocation)?;
        history.extend_from_slice(start.prior().history());
        let mut verified_rows = Vec::new();
        verified_rows.try_reserve_exact(start.count()).map_err(|_| Error::InputAllocation)?;
        let ([state, next, initial], guard) =
            workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take_layer(&lease, &start)?;
        Ok(Self {
            context,
            failed,
            start,
            state: Some(state),
            next: Some(next),
            guard: Some(guard),
            history: Some(history.into_boxed_slice()),
            cursor: 0,
            inflight: false,
            valid: true,
            verification: Some((workspace, lease)),
            verified_rows,
            initial: Some(initial),
            queue: None,
            queue_enabled: false,
        })
    }
    pub(in super::super::super) fn verification_pool(
        &self,
        row: &GdnChunkRow,
    ) -> Result<Option<super::super::super::verification::PoolRow<'ctx>>> {
        if self.verification.is_none() {
            return Ok(None);
        }
        self.validate_row(row, &self.start.binding(), self.context)?;
        self.verification
            .as_ref()
            .map(|(owner, lease)| {
                super::super::super::verification::Workspace::row_pool(owner.clone(), lease.clone(), row)
            })
            .transpose()
    }
    pub(in crate::qwen_forward) fn is_verification(&self) -> bool {
        self.verification.is_some()
    }
    pub(in super::super) fn note(&mut self, error: Error) {
        self.valid = false;
        if let Some((_, lease)) = &self.verification {
            lease.refuse();
        }
        if error == Error::CudaExecution {
            self.failed.set(true);
        }
    }
    pub(in super::super::super) fn refuse(&mut self, error: Error) {
        self.note(error);
    }
    pub(in super::super::super) fn validate_row(
        &self,
        row: &GdnChunkRow,
        binding: &BindingIdentity,
        context: &Context<'_>,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || self.inflight || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        row.validate(&self.start, self.cursor, binding)
    }
    /// Explicit opt-in for the closed one-drain row queue. Verification rows
    /// keep their fixed pool path; the scalar chain stays the default.
    pub(in crate::qwen_forward) fn enable_row_queue(&mut self) -> Result<()> {
        if self.verification.is_some() || !self.valid || self.inflight {
            return Err(Error::IdentityMismatch);
        }
        self.queue_enabled = true;
        Ok(())
    }
    pub(in super::super::super) fn row_queue_enabled(&self) -> bool {
        self.queue_enabled && self.verification.is_none()
    }
    /// Lend the persistent queue for one row; `put_row_queue` returns it. The
    /// first call creates and charges it. A queue lost on an error path is
    /// simply closed by Drop and recreated by the next row.
    pub(in super::super::super) fn take_row_queue(&mut self) -> Result<GdnRowQueue<'ctx>> {
        if !self.row_queue_enabled() {
            return Err(Error::IdentityMismatch);
        }
        match self.queue.take() {
            Some(queue) => Ok(queue),
            None => self.context.gdn_row_queue().map_err(|error| {
                let error = driver_error(error);
                self.note(error);
                error
            }),
        }
    }
    pub(in super::super::super) fn put_row_queue(&mut self, queue: GdnRowQueue<'ctx>) {
        if queue.is_failed() || self.queue.is_some() {
            self.failed.set(true);
            return;
        }
        self.queue = Some(queue);
    }
    /// The authenticated current-state and next-state owners for one queued
    /// recurrence. Nothing is mutated; the step only becomes `inflight` after a
    /// clean complete drain (`complete_queued_step`).
    pub(in super::super::super) fn queue_operands(
        &self,
        row: &GdnChunkRow,
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        if !self.row_queue_enabled() {
            return Err(Error::IdentityMismatch);
        }
        Ok((self.state.as_ref().ok_or(Error::IdentityMismatch)?, self.next.as_ref().ok_or(Error::IdentityMismatch)?))
    }
    pub(in super::super::super) fn complete_queued_step(&mut self, row: &GdnChunkRow) -> Result<()> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        if !self.row_queue_enabled() {
            return Err(Error::IdentityMismatch);
        }
        self.inflight = true;
        Ok(())
    }
    /// The authenticated prior-state and final-state owners for one batched
    /// Strata-prefill step over `rows`, which must be the next consecutive
    /// rows of this chunk starting at the cursor. Nothing is mutated; verification
    /// devices keep their per-row pool path and refuse batches.
    pub(in super::super::super) fn batch_operands(
        &self,
        rows: &[GdnChunkRow],
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        if rows.is_empty() {
            return Err(Error::IdentityMismatch);
        }
        for (offset, row) in rows.iter().enumerate() {
            let cursor = self.cursor.checked_add(offset).ok_or(Error::Overflow)?;
            self.validate_batch_row(row, cursor)?;
        }
        Ok((self.state.as_ref().ok_or(Error::IdentityMismatch)?, self.next.as_ref().ok_or(Error::IdentityMismatch)?))
    }
    pub(in super::super) fn validate_batch_row(&self, row: &GdnChunkRow, cursor: usize) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || self.inflight || self.verification.is_some() {
            return Err(Error::IdentityMismatch);
        }
        row.validate(&self.start, cursor, &self.start.binding())
    }
    /// Genuine current micro-window operands: the micro must be exactly this
    /// chunk's next rows from the cursor (its own capability checks), then the
    /// ordinary consecutive-row validation applies.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn micro_operands(
        &self,
        micro: &GdnChunkMicro,
        binding: &BindingIdentity,
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        micro.validate(&self.start, self.cursor, binding)?;
        self.batch_operands(&micro_rows(micro)?)
    }
    /// Adopt the final state of a micro-window batch that drained clean; the
    /// edges are the micro's own genuine rows.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn finish_micro(
        &mut self,
        micro: &GdnChunkMicro,
        binding: &BindingIdentity,
        history: Box<[f32]>,
    ) -> Result<Vec<ChunkEdge>> {
        micro.validate(&self.start, self.cursor, binding)?;
        self.finish_batch(micro_rows(micro)?, history)
    }
}
