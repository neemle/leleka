//! Moved out of the parent module by STRA-338: impl GdnRowPrefix.

#[allow(unused_imports)]
use super::*;


impl<'lease, 'ctx> GdnRowPrefix<'lease, 'ctx> {
    pub(super) fn ready(&self, step: Step) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.step != step {
            return Err(Error::InvalidQwenShape);
        }
        self.queue.status_handle()?;
        Ok(())
    }
    pub(super) fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    pub(super) fn handle_of(&self, buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.queue.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, 4)?;
        let status = self.queue.status_handle()?;
        if handle.overlaps(bytes, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(handle)
    }
    /// Require the caller's buffer to be the very allocation a previous stage
    /// of this one program produced or scanned; the order is the data flow.
    pub(super) fn same(&self, expected: Option<ffi::BufferHandle>, buffer: &DeviceBuffer<'_>) -> Result<()> {
        match (expected, buffer.handle) {
            (Some(a), Some(b)) if a == b => Ok(()),
            _ => Err(Error::InvalidQwenShape),
        }
    }
    pub(super) fn push_stage(
        &mut self,
        kernel: usize,
        buffers: &[&'lease DeviceBuffer<'lease>],
        epsilon: f32,
    ) -> Result<()> {
        let operation = OPS[kernel];
        let queue = &*self.queue;
        let (_, layout, handles) = admission(
            queue.context,
            buffers,
            Admission {
                operation,
                layout: Ok(operation.layout()),
                asset: qwen_ffi::asset(operation),
                epsilon,
                in_place: false,
            },
        )?;
        let function = queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.qwen[kernel];
        self.commands.push(Command::Qwen(
            function,
            operation,
            Box::new(Arguments::with_layout(operation, layout, handles, epsilon)),
        ));
        self.held.extend_from_slice(buffers);
        Ok(())
    }
    pub(super) fn push_scan(
        &mut self,
        stage: GdnQueueStage,
        buffer: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let source = self.handle_of(buffer, stage.words() * 4)?;
        self.push_scan_range(stage, source, buffer)
    }
    // `held` keeps the whole owner borrowed; `source` may be a fixed subspan of it.
    pub(super) fn push_scan_range(
        &mut self,
        stage: GdnQueueStage,
        source: ffi::BufferHandle,
        owner: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let words = stage.words();
        let queue = &*self.queue;
        let status = queue
            .status_handle()?
            .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        let function = queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.finite;
        self.commands.push(Command::Guard(
            function,
            words as u32,
            ffi::MmqResidentArguments::finite(source, status, 0, words as u32, 0),
        ));
        self.held.push(owner);
        self.checks = stage.slot() + 1;
        Ok(())
    }

    /// Row `row` of a retained batched QKV projection output, scanned as the
    /// first stage of the program. `columns` is the actual whole
    /// `tokens x 10,240` F32 owner of one batched projection; the fixed
    /// 40,960 B row range is derived here (never caller supplied) exactly as the
    /// recurrence derives its Q/K/V ranges from completed whole producers.
    pub fn scan_qkv_columns(
        &mut self,
        columns: &'lease DeviceBuffer<'lease>,
        row: usize,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Alpha)?;
            if self.checks != 0 || self.columns.is_some() {
                return Err(Error::InvalidQwenShape);
            }
            let offset = column_row_offset(columns.bytes, row)?;
            let whole = self.handle_of(columns, columns.bytes)?;
            let range = whole.checked_subspan(columns.bytes, offset, QKV_BYTES)?;
            range.validate_projection_extent(QKV_BYTES, 4)?;
            self.push_scan_range(GdnQueueStage::Qkv, range, columns)?;
            self.columns = Some((whole, row, range));
            Ok(())
        })();
        self.latch(result)
    }
    /// Device-only projection output of the Alpha role (48 words).
    pub fn scan_alpha(&mut self, alpha: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::Alpha)?;
            let handle = self.handle_of(alpha, 192)?;
            // Host-imported QKV was already finite-checked by its producer;
            // its slot stays at the reset zero.
            self.checks = self.checks.max(GdnQueueStage::Qkv.slot() + 1);
            self.push_scan(GdnQueueStage::Alpha, alpha)?;
            self.alpha = Some(handle);
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Device-only projection output of the raw Beta role (48 words).
    pub fn scan_beta_raw(&mut self, beta_raw: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::BetaRaw)?;
            let handle = self.handle_of(beta_raw, 192)?;
            self.push_scan(GdnQueueStage::BetaRaw, beta_raw)?;
            self.beta_raw = Some(handle);
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Original convolution, then the raw, next-history and H scans in the
    /// legacy readback order.
    pub fn conv_silu(
        &mut self,
        history: &'lease DeviceBuffer<'lease>,
        qkv: &'lease DeviceBuffer<'lease>,
        weights: &'lease DeviceBuffer<'lease>,
        next_history: &'lease DeviceBuffer<'lease>,
        raw: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Conv)?;
            if self.columns.is_some() {
                return Err(Error::InvalidQwenShape);
            }
            self.push_stage(CONV, &[history, qkv, weights, next_history, raw, h], 0.0)?;
            self.push_scan(GdnQueueStage::ConvRaw, raw)?;
            self.push_scan(GdnQueueStage::NextHistory, next_history)?;
            self.push_scan(GdnQueueStage::ConvH, h)?;
            self.next_history = next_history.handle;
            self.h = h.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// The same convolution over the retained, already scanned QKV row. The
    /// whole batched owner is admitted first; only the fixed row range is
    /// derived from it.
    #[allow(clippy::too_many_arguments)] // Six fixed source-defined owners and the row.
    pub fn conv_silu_columns(
        &mut self,
        history: &'lease DeviceBuffer<'lease>,
        columns: &'lease DeviceBuffer<'lease>,
        row: usize,
        weights: &'lease DeviceBuffer<'lease>,
        next_history: &'lease DeviceBuffer<'lease>,
        raw: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Conv)?;
            let (whole, scanned_row, range) = self.columns.ok_or(Error::InvalidQwenShape)?;
            if scanned_row != row || columns.handle != Some(whole) {
                return Err(Error::InvalidQwenShape);
            }
            let original = Operation::GdnConv.layout();
            let mut layout = original;
            layout.bytes[1] = columns.bytes;
            let queue = &*self.queue;
            let (_, _, owners) = admission(
                queue.context,
                &[history, columns, weights, next_history, raw, h],
                Admission {
                    operation: Operation::GdnConv,
                    layout: Ok(layout),
                    asset: qwen_ffi::asset(Operation::GdnConv),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            let mut handles = owners;
            handles[1] = range;
            ranges_layout(Operation::GdnConv, original, handles, original.bytes, false)?;
            let function = queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.qwen[CONV];
            self.commands.push(Command::Qwen(
                function,
                Operation::GdnConv,
                Box::new(Arguments::with_layout(
                    Operation::GdnConv,
                    original,
                    handles,
                    0.0,
                )),
            ));
            self.held
                .extend_from_slice(&[history, columns, weights, next_history, raw, h]);
            self.push_scan(GdnQueueStage::ConvRaw, raw)?;
            self.push_scan(GdnQueueStage::NextHistory, next_history)?;
            self.push_scan(GdnQueueStage::ConvH, h)?;
            self.next_history = next_history.handle;
            self.h = h.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Original Q/K L2 kernel into the whole 10,240-word slot; the scan covers
    /// the initialized tail too, as the scalar chain's full readback did.
    pub fn qk_l2(
        &mut self,
        h: &'lease DeviceBuffer<'lease>,
        qk: &'lease DeviceBuffer<'lease>,
        epsilon: f32,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Qk)?;
            self.same(self.h, h)?;
            self.push_stage(QK, &[h, qk], epsilon)?;
            self.push_scan(GdnQueueStage::Qk, qk)?;
            self.qk = qk.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    pub fn beta_sigmoid(
        &mut self,
        beta_raw: &'lease DeviceBuffer<'lease>,
        sigmoid: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Sigmoid)?;
            self.same(self.beta_raw, beta_raw)?;
            self.push_stage(BETA, &[beta_raw, sigmoid], 0.0)?;
            self.push_scan(GdnQueueStage::Sigmoid, sigmoid)?;
            self.sigmoid = sigmoid.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    pub fn gate_softplus(
        &mut self,
        alpha: &'lease DeviceBuffer<'lease>,
        dt: &'lease DeviceBuffer<'lease>,
        a: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Gate)?;
            self.same(self.alpha, alpha)?;
            self.push_stage(GATE, &[alpha, dt, a, gate], 0.0)?;
            self.push_scan(GdnQueueStage::Gate, gate)?;
            self.gate = gate.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// The unchanged recurrence over fixed Q/K/V ranges of the completed whole
    /// producers, exactly as `gdn_step_from_products_f32` admits them, then
    /// the full next-state scan and the readout scan. The queue's own finite
    /// function scans the next state; `GdnStateFiniteGuard` is not involved.
    #[allow(clippy::too_many_arguments)] // Seven fixed source-defined owners.
    pub fn recurrence(
        &mut self,
        state: &'lease DeviceBuffer<'lease>,
        qk: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
        beta: &'lease DeviceBuffer<'lease>,
        next_state: &'lease DeviceBuffer<'lease>,
        readout: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Recurrence)?;
            self.same(self.qk, qk)?;
            self.same(self.h, h)?;
            self.same(self.gate, gate)?;
            self.same(self.sigmoid, beta)?;
            let original = Operation::GdnStep.layout();
            // Admit the WHOLE real allocations, including aliases outside the
            // consumed ranges, before deriving any private pointer operands.
            let mut whole = original;
            whole.bytes = [
                STATE_BYTES,
                QK_BYTES,
                QK_BYTES,
                192,
                192,
                STATE_BYTES,
                24_576,
                0,
                0,
            ];
            whole.align = [4; 9];
            whole.count = 7;
            whole.outputs = 0b110_0000;
            let queue = &*self.queue;
            let (_, _, owners) = admission(
                queue.context,
                &[state, qk, h, gate, beta, next_state, readout],
                Admission {
                    operation: Operation::GdnStep,
                    layout: Ok(whole),
                    asset: qwen_ffi::asset(Operation::GdnStep),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            let status = queue.status_handle()?;
            for owner in &owners[..7] {
                if owner.overlaps(1, status, STATUS_BYTES) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            let q = owners[1].checked_subspan(QK_BYTES, 0, 8192)?;
            let k = owners[1].checked_subspan(QK_BYTES, 8192, 8192)?;
            let v = owners[2].checked_subspan(QK_BYTES, 16_384, 24_576)?;
            let handles = [
                owners[0], q, k, v, owners[3], owners[4], owners[5], owners[6], owners[0],
            ];
            ranges_layout(Operation::GdnStep, original, handles, original.bytes, false)?;
            let function = queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.qwen[STEP];
            self.commands.push(Command::Qwen(
                function,
                Operation::GdnStep,
                Box::new(Arguments::with_layout(
                    Operation::GdnStep,
                    original,
                    handles,
                    0.0,
                )),
            ));
            self.held
                .extend_from_slice(&[state, qk, h, gate, beta, next_state, readout]);
            // Earliest full-state refusal precedes the readout, as before.
            self.push_scan(GdnQueueStage::NextState, next_state)?;
            self.push_scan(GdnQueueStage::Readout, readout)?;
            self.readout = readout.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Device-only projection output of the Z role (6,144 words).
    pub fn scan_z(&mut self, z: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::Z)?;
            self.push_scan(GdnQueueStage::Z, z)?;
            self.z = z.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    pub fn out_norm(
        &mut self,
        readout: &'lease DeviceBuffer<'lease>,
        z: &'lease DeviceBuffer<'lease>,
        gamma: &'lease DeviceBuffer<'lease>,
        normalized: &'lease DeviceBuffer<'lease>,
        epsilon: f32,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::OutNorm)?;
            self.same(self.readout, readout)?;
            self.same(self.z, z)?;
            self.push_stage(OUT_NORM, &[readout, z, gamma, normalized], epsilon)?;
            self.push_scan(GdnQueueStage::Normalized, normalized)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Select the already produced next-history owner for the single bounded
    /// D2H performed inside the final drain. No other range is exposed.
    pub fn fetch_next_history(&mut self, next_history: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            if self.fetch.is_some() {
                return Err(Error::InvalidQwenShape);
            }
            self.same(self.next_history, next_history)?;
            let handle = self.handle_of(next_history, HISTORY_BYTES)?;
            self.held.push(next_history);
            self.fetch = Some(handle);
            Ok(())
        })();
        self.latch(result)
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats
    /// a later admission error; an admission error with a clean prefix is the
    /// returned error. No usable history is returned on numerical refusal.
    pub fn finish(mut self) -> Result<GdnRowCompletion> {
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
        Ok(GdnRowCompletion {
            refusal: drained.refusal,
            next_history: if drained.refusal.is_none() {
                drained.next_history
            } else {
                None
            },
        })
    }

    pub(super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.queue.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let mut fetched = staging(if write_fetch { HISTORY_BYTES } else { 0 })?;
        if !self.commands.is_empty() {
            let zero = self
                .queue
                .kernels
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .zero;
            let mut reset = ffi::MmqResidentArguments::zero(status, SLOTS as u32);
            let context = self.queue.context;
            let guard = context.enter().inspect_err(|_| {
                self.queue.failed = true;
                context.poisoned.set(true);
            })?;
            let mut operation =
                context
                    .driver
                    .api
                    .launch_mmq_resident(zero, SLOTS as u32, &mut reset);
            for command in &mut self.commands {
                if operation.is_err() {
                    break;
                }
                operation = command.launch(context);
            }
            if operation.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && write_fetch {
                let source = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(source, &mut fetched);
            }
            let sync = context.driver.api.synchronize();
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.queue.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging
                // owner and every borrowed buffer; Context poison forbids reuse.
                std::mem::forget((reset, self.commands, self.held, statuses, fetched));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain GDN row drain"));
            }
            combine(combine(operation, sync), pop)?;
        }
        let (_, refusal) = match decode_statuses(&statuses, self.checks) {
            Ok(decoded) => decoded,
            Err(error) => {
                self.queue.failed = true;
                self.queue.context.poisoned.set(true);
                return Err(error);
            }
        };
        let next_history = if write_fetch && refusal.is_none() {
            let mut values = Vec::new();
            values
                .try_reserve_exact(HISTORY_BYTES / 4)
                .map_err(|_| Error::HostAllocation)?;
            values.extend(
                fetched
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
            Some(values.into_boxed_slice())
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            next_history,
        })
    }
}
