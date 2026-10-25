//! Closed GDN row stage queue. One ordered prefix of the fixed original GDN
//! kernels, each followed by a complete F32 finite scan, drained with ONE
//! completion fence. It replaces only the discarded host intermediates of the
//! scalar chain; arithmetic assets, operand geometry and the causal recurrence
//! are the existing ones. It is not a certificate of source, role or row.
use super::*;

const SLOTS: usize = 13;
const STATUS_BYTES: usize = SLOTS * 4;
const HISTORY_BYTES: usize = 122_880;
const STATE_BYTES: usize = 3_145_728;
const QK_BYTES: usize = 40_960;
const QKV_BYTES: usize = 40_960;
const MAX_COLUMN_ROWS: usize = 64;
const OPS: [Operation; 6] = [
    Operation::GdnConv,
    Operation::GdnQk,
    Operation::GdnBeta,
    Operation::GdnGate,
    Operation::GdnStep,
    Operation::GdnOutNorm,
];
const CONV: usize = 0;
const QK: usize = 1;
const BETA: usize = 2;
const GATE: usize = 3;
const STEP: usize = 4;
const OUT_NORM: usize = 5;

/// Full-buffer finite stage, in the fixed program order of one GDN chunk row.
/// A status slot index is the position of the stage in this order, so the
/// earliest set slot is the earliest refusal of the scalar chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnQueueStage {
    Qkv,
    Alpha,
    BetaRaw,
    ConvRaw,
    NextHistory,
    ConvH,
    Qk,
    Sigmoid,
    Gate,
    NextState,
    Readout,
    Z,
    Normalized,
}
const STAGES: [GdnQueueStage; SLOTS] = [
    GdnQueueStage::Qkv,
    GdnQueueStage::Alpha,
    GdnQueueStage::BetaRaw,
    GdnQueueStage::ConvRaw,
    GdnQueueStage::NextHistory,
    GdnQueueStage::ConvH,
    GdnQueueStage::Qk,
    GdnQueueStage::Sigmoid,
    GdnQueueStage::Gate,
    GdnQueueStage::NextState,
    GdnQueueStage::Readout,
    GdnQueueStage::Z,
    GdnQueueStage::Normalized,
];
impl GdnQueueStage {
    /// Exact F32 word count of the whole buffer this stage scans.
    pub const fn words(self) -> usize {
        match self {
            Self::Alpha | Self::BetaRaw | Self::Sigmoid | Self::Gate => 48,
            Self::Qkv | Self::ConvRaw | Self::ConvH | Self::Qk => 10_240,
            Self::NextHistory => 30_720,
            Self::NextState => 786_432,
            Self::Readout | Self::Z | Self::Normalized => 6_144,
        }
    }
    const fn slot(self) -> usize {
        self as usize
    }
}

/// Position of the next admissible call in the one closed row program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Alpha,
    BetaRaw,
    Conv,
    Qk,
    Sigmoid,
    Gate,
    Recurrence,
    Z,
    OutNorm,
    Done,
}
impl Step {
    const fn next(self) -> Self {
        match self {
            Self::Alpha => Self::BetaRaw,
            Self::BetaRaw => Self::Conv,
            Self::Conv => Self::Qk,
            Self::Qk => Self::Sigmoid,
            Self::Sigmoid => Self::Gate,
            Self::Gate => Self::Recurrence,
            Self::Recurrence => Self::Z,
            Self::Z => Self::OutNorm,
            Self::OutNorm | Self::Done => Self::Done,
        }
    }
}

/// Decode the staged status words. Slots at or beyond `checks` must be zero and
/// every used slot is exactly 0 (finite) or 1 (non-finite); anything else is a
/// driver witness error, never a numerical refusal.
fn decode_statuses(bytes: &[u8], checks: usize) -> Result<([u32; SLOTS], Option<GdnQueueStage>)> {
    if bytes.len() != STATUS_BYTES || checks > SLOTS {
        return Err(Error::InvalidQwenShape);
    }
    let mut decoded = [0u32; SLOTS];
    for (i, (out, word)) in decoded.iter_mut().zip(bytes.as_chunks::<4>().0).enumerate() {
        *out = u32::from_le_bytes(*word);
        if *out & !1 != 0 || (i >= checks && *out != 0) {
            return Err(Error::InvalidDriverValue("GDN row numeric witness"));
        }
    }
    let refusal = decoded
        .iter()
        .take(checks)
        .position(|status| *status != 0)
        .map(|slot| STAGES[slot]);
    Ok((decoded, refusal))
}

/// Byte offset of one batched QKV row inside its actual whole owner. The owner
/// is exactly `tokens x 40,960` bytes for 1..=64 tokens; nothing else is a row.
fn column_row_offset(total: usize, row: usize) -> Result<usize> {
    if total == 0 || !total.is_multiple_of(QKV_BYTES) {
        return Err(Error::InvalidQwenShape);
    }
    let rows = total / QKV_BYTES;
    if rows > MAX_COLUMN_ROWS || row >= rows {
        return Err(Error::InvalidQwenShape);
    }
    Ok(row * QKV_BYTES)
}

struct Kernels {
    qwen: [ffi::FunctionHandle; 6],
    zero: ffi::FunctionHandle,
    finite: ffi::FunctionHandle,
}

/// Persistent owner of one status allocation, the finite helper module and the
/// six fixed GDN kernel handles. Create and charge it before lazy cache growth.
pub struct GdnRowQueue<'ctx> {
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    kernels: Option<Kernels>,
    failed: bool,
}

/// Fixed ordered prefix. No command is launched by construction or appending;
/// the whole prefix runs at `finish`, under one synchronization.
pub struct GdnRowPrefix<'lease, 'ctx> {
    queue: &'lease mut GdnRowQueue<'ctx>,
    held: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command>,
    step: Step,
    checks: usize,
    refusal: Option<Error>,
    columns: Option<(ffi::BufferHandle, usize, ffi::BufferHandle)>,
    alpha: Option<ffi::BufferHandle>,
    beta_raw: Option<ffi::BufferHandle>,
    next_history: Option<ffi::BufferHandle>,
    h: Option<ffi::BufferHandle>,
    qk: Option<ffi::BufferHandle>,
    sigmoid: Option<ffi::BufferHandle>,
    gate: Option<ffi::BufferHandle>,
    readout: Option<ffi::BufferHandle>,
    z: Option<ffi::BufferHandle>,
    fetch: Option<ffi::BufferHandle>,
}

/// Completed drain. A numerical refusal withholds the canonical next history.
pub struct GdnRowCompletion {
    refusal: Option<GdnQueueStage>,
    next_history: Option<Box<[f32]>>,
}
impl GdnRowCompletion {
    /// Earliest non-finite stage, in program order, if any.
    pub fn numerical_refusal(&self) -> Option<GdnQueueStage> {
        self.refusal
    }
    /// The 30,720-word canonical next history, fully scanned finite on device.
    pub fn into_next_history(self) -> std::result::Result<Box<[f32]>, GdnQueueStage> {
        match (self.refusal, self.next_history) {
            (Some(stage), _) => Err(stage),
            (None, Some(history)) => Ok(history),
            (None, None) => Err(GdnQueueStage::NextHistory),
        }
    }
}

impl Context<'_> {
    pub fn gdn_row_queue(&self) -> Result<GdnRowQueue<'_>> {
        GdnRowQueue::new(self)
    }
}

impl<'ctx> GdnRowQueue<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for operation in OPS {
            qwen_ffi::asset(operation)
                .ok_or(Error::UnsupportedQwenOperation)?
                .validate(operation)?;
        }
        if context
            .allocated_bytes()
            .checked_add(STATUS_BYTES)
            .is_none_or(|n| n > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            status: None,
            module: None,
            kernels: None,
            failed: false,
        };
        let result = (|| {
            owner.status = Some(context.allocate(STATUS_BYTES)?);
            let guard = context.enter()?;
            let load = (|| {
                let mut qwen = [None; 6];
                for (i, operation) in OPS.into_iter().enumerate() {
                    let asset =
                        qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
                    qwen[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
                }
                let module = context.driver.api.load_mmq_resident()?;
                owner.module = Some(module);
                Ok(Kernels {
                    qwen: qwen.map(|function| function.expect("every GDN kernel resolved")),
                    zero: context.driver.api.mmq_resident_function(module, 0)?,
                    finite: context.driver.api.mmq_resident_function(module, 1)?,
                })
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            owner.kernels = Some(combine(load, pop)?);
            Ok(())
        })();
        if let Err(error) = result {
            return combine(Err(error), owner.close_inner());
        }
        Ok(owner)
    }
    fn status_handle(&self) -> Result<ffi::BufferHandle> {
        if self.is_failed() || self.kernels.is_none() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let buffer = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != STATUS_BYTES {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(STATUS_BYTES, 4)?;
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handle)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    /// Actual private status allocation only; row buffers are caller owned.
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, |status| status.bytes)
    }
    /// Owned staging only. Every buffer is borrowed again at its own seam.
    pub fn begin<'lease>(&'lease mut self) -> Result<GdnRowPrefix<'lease, 'ctx>> {
        self.status_handle()?;
        let mut held = Vec::new();
        held.try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        Ok(GdnRowPrefix {
            queue: self,
            held,
            commands,
            step: Step::Alpha,
            checks: 0,
            refusal: None,
            columns: None,
            alpha: None,
            beta_raw: None,
            next_history: None,
            h: None,
            qk: None,
            sigmoid: None,
            gate: None,
            readout: None,
            z: None,
            fetch: None,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}

impl<'lease, 'ctx> GdnRowPrefix<'lease, 'ctx> {
    fn ready(&self, step: Step) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.step != step {
            return Err(Error::InvalidQwenShape);
        }
        self.queue.status_handle()?;
        Ok(())
    }
    fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    fn handle_of(&self, buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<ffi::BufferHandle> {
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
    fn same(&self, expected: Option<ffi::BufferHandle>, buffer: &DeviceBuffer<'_>) -> Result<()> {
        match (expected, buffer.handle) {
            (Some(a), Some(b)) if a == b => Ok(()),
            _ => Err(Error::InvalidQwenShape),
        }
    }
    fn push_stage(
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
    fn push_scan(
        &mut self,
        stage: GdnQueueStage,
        buffer: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let source = self.handle_of(buffer, stage.words() * 4)?;
        self.push_scan_range(stage, source, buffer)
    }
    // `held` keeps the whole owner borrowed; `source` may be a fixed subspan of it.
    fn push_scan_range(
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

    fn drain(mut self, fetch: bool) -> Result<Drained> {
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
struct Drained {
    refusal: Option<GdnQueueStage>,
    deferred: Option<Error>,
    next_history: Option<Box<[f32]>>,
}

impl GdnRowQueue<'_> {
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.kernels = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            let release = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        if let Some(module) = self.module.take() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = self.context.driver.api.unload(module);
                        let pop = guard.finish();
                        combine(unload, pop)
                    }
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poisoned.set(true);
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for GdnRowQueue<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}
enum Command {
    Guard(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Qwen(ffi::FunctionHandle, Operation, Box<Arguments>),
}
impl Command {
    fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Guard(f, words, a) => api.launch_mmq_resident(*f, *words, a),
            Self::Qwen(f, operation, a) => api.launch_qwen(*f, *operation, a),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn stage_slots_follow_program_order_and_word_counts_match_roles() {
        for (index, stage) in STAGES.into_iter().enumerate() {
            assert_eq!(stage.slot(), index);
        }
        let total: usize = STAGES.into_iter().map(GdnQueueStage::words).sum();
        assert_eq!(total, 48 * 4 + 10_240 * 4 + 30_720 + 786_432 + 6_144 * 3);
        assert_eq!(GdnQueueStage::NextState.words() * 4, STATE_BYTES);
        assert_eq!(GdnQueueStage::NextHistory.words() * 4, HISTORY_BYTES);
        assert_eq!(GdnQueueStage::Qk.words() * 4, QK_BYTES);
    }

    #[test]
    fn column_rows_are_only_whole_batch_multiples_of_one_qkv_row() {
        assert_eq!(column_row_offset(QKV_BYTES, 0).unwrap(), 0);
        assert_eq!(column_row_offset(3 * QKV_BYTES, 2).unwrap(), 2 * QKV_BYTES);
        assert_eq!(
            column_row_offset(64 * QKV_BYTES, 63).unwrap(),
            63 * QKV_BYTES
        );
        for (total, row) in [
            (0, 0),
            (QKV_BYTES - 4, 0),
            (QKV_BYTES + 4, 0),
            (3 * QKV_BYTES, 3),
            (65 * QKV_BYTES, 0),
            (QKV_BYTES, usize::MAX),
        ] {
            assert!(matches!(
                column_row_offset(total, row),
                Err(Error::InvalidQwenShape)
            ));
        }
    }

    #[test]
    fn row_program_has_one_fixed_order_and_ends() {
        let mut step = Step::Alpha;
        let mut seen = Vec::new();
        while step != Step::Done {
            seen.push(step);
            step = step.next();
        }
        assert_eq!(
            seen,
            [
                Step::Alpha,
                Step::BetaRaw,
                Step::Conv,
                Step::Qk,
                Step::Sigmoid,
                Step::Gate,
                Step::Recurrence,
                Step::Z,
                Step::OutNorm
            ]
        );
        assert_eq!(Step::Done.next(), Step::Done);
    }

    #[test]
    fn earliest_status_in_program_order_is_the_refusal() {
        let mut words = [0u32; SLOTS];
        assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap().1, None);
        words[GdnQueueStage::Gate.slot()] = 1;
        words[GdnQueueStage::NextState.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&words), SLOTS).unwrap().1,
            Some(GdnQueueStage::Gate)
        );
        words[GdnQueueStage::Alpha.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&words), SLOTS).unwrap().1,
            Some(GdnQueueStage::Alpha)
        );
    }

    #[test]
    fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
        let mut words = [0u32; SLOTS];
        words[GdnQueueStage::Z.slot()] = 1;
        // Only the first Z-1 stages were admitted: a set unused slot is invalid.
        assert!(matches!(
            decode_statuses(&bytes(&words), GdnQueueStage::Z.slot()),
            Err(Error::InvalidDriverValue(_))
        ));
        words[GdnQueueStage::Z.slot()] = 2;
        assert!(matches!(
            decode_statuses(&bytes(&words), SLOTS),
            Err(Error::InvalidDriverValue(_))
        ));
        assert!(matches!(
            decode_statuses(&bytes(&words)[..STATUS_BYTES - 4], SLOTS),
            Err(Error::InvalidQwenShape)
        ));
        assert!(matches!(
            decode_statuses(&bytes(&[0; SLOTS]), SLOTS + 1),
            Err(Error::InvalidQwenShape)
        ));
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gdn_closed_queue_gpu.rs"]
mod gpu;
