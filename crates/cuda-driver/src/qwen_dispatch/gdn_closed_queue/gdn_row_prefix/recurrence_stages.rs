//! Later stages of the GDN row program: Q/K L2, beta sigmoid, gate softplus, the recurrence over fixed Q/K/V ranges,
//! the Z scan, output norm, selecting the history to fetch, and finish, which drains the whole prefix once.

use super::{
    Admission, Arguments, BETA, Command, DeviceBuffer, Error, GATE, GdnOutNormBuffers, GdnQueueStage,
    GdnRecurrenceBuffers, GdnRowCompletion, GdnRowPrefix, HISTORY_BYTES, OUT_NORM, Operation, QK, QK_BYTES, Result,
    STATE_BYTES, STATUS_BYTES, STEP, Step, admission, ffi, qwen_ffi, ranges_layout,
};

impl<'lease, 'ctx> GdnRowPrefix<'lease, 'ctx> {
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
    pub fn recurrence(&mut self, buffers: GdnRecurrenceBuffers<'lease>) -> Result<()> {
        let GdnRecurrenceBuffers { state, qk, h, gate, beta, next_state, readout } = buffers;
        let bufs = [state, qk, h, gate, beta, next_state, readout];
        let result = (|| {
            self.ready(Step::Recurrence)?;
            self.same(self.qk, qk)?;
            self.same(self.h, h)?;
            self.same(self.gate, gate)?;
            self.same(self.sigmoid, beta)?;
            let owners = self.admit_whole_step(&bufs)?;
            let handles = self.step_handles(owners)?;
            self.push_recurrence(bufs, handles)
        })();
        self.latch(result)
    }
    /// Admits the WHOLE real allocations, including aliases outside the consumed ranges, before any private
    /// pointer operand is derived.
    fn admit_whole_step(&self, bufs: &[&'lease DeviceBuffer<'lease>; 7]) -> Result<[ffi::BufferHandle; 9]> {
        let original = Operation::GdnStep.layout();
        let mut whole = original;
        whole.bytes = [STATE_BYTES, QK_BYTES, QK_BYTES, 192, 192, STATE_BYTES, 24_576, 0, 0];
        whole.align = [4; 9];
        whole.count = 7;
        whole.outputs = 0b110_0000;
        let queue = &*self.queue;
        let (_, _, owners) = admission(
            queue.context,
            bufs,
            Admission {
                operation: Operation::GdnStep,
                layout: Ok(whole),
                asset: qwen_ffi::asset(Operation::GdnStep),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        Ok(owners)
    }
    /// The consumed Q/K/V ranges of the admitted owners, none of which may overlap the status words.
    fn step_handles(&self, owners: [ffi::BufferHandle; 9]) -> Result<[ffi::BufferHandle; 9]> {
        let original = Operation::GdnStep.layout();
        let status = self.queue.status_handle()?;
        for owner in &owners[..7] {
            if owner.overlaps(1, status, STATUS_BYTES) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let q = owners[1].checked_subspan(QK_BYTES, 0, 8192)?;
        let k = owners[1].checked_subspan(QK_BYTES, 8192, 8192)?;
        let v = owners[2].checked_subspan(QK_BYTES, 16_384, 24_576)?;
        let handles = [owners[0], q, k, v, owners[3], owners[4], owners[5], owners[6], owners[0]];
        ranges_layout(Operation::GdnStep, original, handles, original.bytes, false)?;
        Ok(handles)
    }
    fn push_recurrence(
        &mut self,
        bufs: [&'lease DeviceBuffer<'lease>; 7],
        handles: [ffi::BufferHandle; 9],
    ) -> Result<()> {
        let original = Operation::GdnStep.layout();
        let [_, _, _, _, _, next_state, readout] = bufs;
        let function = self.queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.qwen[STEP];
        self.commands.push(Command::Qwen(
            function,
            Operation::GdnStep,
            Box::new(Arguments::with_layout(Operation::GdnStep, original, handles, 0.0)),
        ));
        self.held.extend_from_slice(&bufs);
        // Earliest full-state refusal precedes the readout, as before.
        self.push_scan(GdnQueueStage::NextState, next_state)?;
        self.push_scan(GdnQueueStage::Readout, readout)?;
        self.readout = readout.handle;
        self.step = self.step.next();
        Ok(())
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
    pub fn out_norm(&mut self, buffers: GdnOutNormBuffers<'lease>, epsilon: f32) -> Result<()> {
        let GdnOutNormBuffers { readout, z, gamma, normalized } = buffers;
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
            next_history: if drained.refusal.is_none() { drained.next_history } else { None },
        })
    }
}
