//! Vocabulary and lifecycle of the GDN row queue: finite-scan stage sizes, program step order, status-word decoding,
//! batched QKV row offsets, the completion result, and opening the queue (status buffer, six kernels).

use super::{
    Context, Error, GdnQueueStage, GdnRowCompletion, GdnRowPrefix, GdnRowQueue, Kernels, MAX_COLUMN_ROWS, OPS,
    QKV_BYTES, Result, SLOTS, STAGES, STATUS_BYTES, Step, combine, ffi, qwen_ffi, registered,
};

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
    pub(super) const fn slot(self) -> usize {
        self as usize
    }
}
impl Step {
    pub(super) const fn next(self) -> Self {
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
pub(super) fn decode_statuses(bytes: &[u8], checks: usize) -> Result<([u32; SLOTS], Option<GdnQueueStage>)> {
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
    let refusal = decoded.iter().take(checks).position(|status| *status != 0).map(|slot| STAGES[slot]);
    Ok((decoded, refusal))
}

/// Byte offset of one batched QKV row inside its actual whole owner. The owner
/// is exactly `tokens x 40,960` bytes for 1..=64 tokens; nothing else is a row.
pub(super) fn column_row_offset(total: usize, row: usize) -> Result<usize> {
    if total == 0 || !total.is_multiple_of(QKV_BYTES) {
        return Err(Error::InvalidQwenShape);
    }
    let rows = total / QKV_BYTES;
    if rows > MAX_COLUMN_ROWS || row >= rows {
        return Err(Error::InvalidQwenShape);
    }
    Ok(row * QKV_BYTES)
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
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for operation in OPS {
            qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?.validate(operation)?;
        }
        if context.allocated_bytes().checked_add(STATUS_BYTES).is_none_or(|n| n > context.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { context, status: None, module: None, kernels: None, failed: false };
        let result = owner.open();
        if let Err(error) = result {
            return combine(Err(error), owner.close_inner());
        }
        Ok(owner)
    }
    /// Allocates the status buffer and loads the kernels under the context; the restore failing poisons it.
    fn open(&mut self) -> Result<()> {
        let context = self.context;
        self.status = Some(context.allocate(STATUS_BYTES)?);
        let guard = context.enter()?;
        let load = self.load_kernels();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        self.kernels = Some(combine(load, pop)?);
        Ok(())
    }
    /// Resolves the six GDN kernels and the finite-scan helper module (kept in `self.module`).
    fn load_kernels(&mut self) -> Result<Kernels> {
        let context = self.context;
        let mut qwen = [None; 6];
        for (i, operation) in OPS.into_iter().enumerate() {
            let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
            qwen[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
        }
        let module = context.driver.api.load_mmq_resident()?;
        self.module = Some(module);
        Ok(Kernels {
            qwen: qwen.map(|function| function.expect("every GDN kernel resolved")),
            zero: context.driver.api.mmq_resident_function(module, 0)?,
            finite: context.driver.api.mmq_resident_function(module, 1)?,
        })
    }
    pub(super) fn status_handle(&self) -> Result<ffi::BufferHandle> {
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
        held.try_reserve_exact(24).map_err(|_| Error::HostAllocation)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(24).map_err(|_| Error::HostAllocation)?;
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
