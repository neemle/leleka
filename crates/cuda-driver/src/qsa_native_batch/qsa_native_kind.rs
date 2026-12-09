//! Construction and buffer handling of the QSA native batch workspace: weight format table (Q4_K, Q5_K, Q6_K,
//! IQ4_XS), capacity and budget admission, module loading, span checks, host upload and readback, Context hooks.

use super::{
    Context, DEQUANT_PTX, DeviceBuffer, Error, KernelModule, NativeBatchWorkspace, PTX, QsaNativeBatchWorkspace,
    QsaNativeKind, QsaNativePacking, QsaWidths, RESERVE, Result, combine, ffi, batch_sizes,
};
use crate::Dims;

/// The entries of the native dequantization module a QSA projection loads, in `QsaNativeKind::entry` order.
pub(crate) const QSA_DEQUANT_ENTRIES: &[&std::ffi::CStr] = &[
    c"leleka_native_dequant_f16_q4_k",
    c"leleka_native_dequant_f16_q5_k",
    c"leleka_native_dequant_f16_q6_k",
    c"leleka_native_dequant_f16_iq4_xs",
    c"leleka_native_dequant_f16_q8_0",
];

impl QsaNativeKind {
    /// The position of this kind's decoder in `QSA_DEQUANT_ENTRIES`.
    pub(crate) fn entry(self) -> usize {
        match self {
            Self::Q4K => 0,
            Self::Q5K => 1,
            Self::Q6K => 2,
            Self::Iq4Xs => 3,
            Self::Q8_0 => 4,
        }
    }
    /// Bytes of one block of this kind.
    pub(crate) fn block(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
            Self::Q8_0 => 34,
        }
    }
    /// Values one block holds: 256 for the K-quants and IQ4_XS, 32 for Q8_0.
    pub(crate) fn block_values(self) -> usize {
        match self {
            Self::Q8_0 => 32,
            _ => 256,
        }
    }
    /// Bytes of one row of `k` values; `k` is a multiple of the block.
    pub(crate) fn row_bytes(self, k: usize) -> usize {
        k / self.block_values() * self.block()
    }
}
impl Context<'_> {
    pub fn qsa_native_batch_workspace(&self, packing: QsaNativePacking) -> Result<QsaNativeBatchWorkspace<'_>> {
        QsaNativeBatchWorkspace::new(self, packing)
    }
    pub fn qsa_native_batch_workspace_for_prompt(
        &self,
        packing: QsaNativePacking,
        capacity: usize,
    ) -> Result<QsaNativeBatchWorkspace<'_>> {
        QsaNativeBatchWorkspace::new_capacity(self, packing, capacity)
    }
}
pub(super) fn encoded(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)
        .map_err(|_| Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    Ok(bytes)
}
impl<'ctx> QsaNativeBatchWorkspace<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, packing: QsaNativePacking) -> Result<Self> {
        Self::new_capacity(context, packing, 64)
    }
    pub(super) fn new_capacity(
        context: &'ctx Context<'ctx>,
        packing: QsaNativePacking,
        capacity: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let widths = QsaWidths::of(context.dims());
        let (sizes, dequant_ptx) = admit_capacity(context, widths, capacity)?;
        let mut owner = Self {
            capacity,
            widths,
            sizes,
            context,
            buffers: std::array::from_fn(|_| None),
            packing,
            module: None,
            dequant: None,
            scalars: Box::new([1., 0., 1.]),
            failed: false,
        };
        if let Err(primary) = owner.allocate_and_load(sizes, dequant_ptx) {
            let _ = owner.close();
            return Err(primary);
        }
        Ok(owner)
    }
    /// Allocates the eight buffers, loads the pack and dequant modules inside the context and checks the reserve.
    fn allocate_and_load(&mut self, sizes: [usize; 8], dequant_ptx: &'static [u8]) -> Result<()> {
        let context = self.context;
        for (i, n) in sizes.into_iter().enumerate() {
            self.buffers[i] = Some(context.allocate(n)?);
        }
        let guard = context.enter()?;
        let loaded = self.load_modules(dequant_ptx);
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        combine(loaded, pop)?;
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn load_modules(&mut self, dequant_ptx: &'static [u8]) -> Result<()> {
        self.module = Some(KernelModule::load(PTX, &[c"qsa_pack", c"qsa_gate_pack", c"qsa_scan_half"])?);
        self.dequant = Some(KernelModule::load(dequant_ptx, QSA_DEQUANT_ENTRIES)?);
        Ok(())
    }
    /// Device bytes of the workspace of the model with `dims` at `capacity` rows.
    pub fn prompt_device_bytes(dims: Dims, capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        batch_sizes::total_bytes(QsaWidths::of(dims), capacity).ok_or(Error::BudgetExceeded)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// The projection widths of the model this workspace was sized for.
    pub fn widths(&self) -> QsaWidths {
        self.widths
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn handle(&self, slot: usize, bytes: usize) -> Result<ffi::BufferHandle> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.buffers.get(slot).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(b.context, self.context) || b.len() != self.sizes[slot] || bytes == 0 || bytes > b.len() {
            return Err(Error::InvalidQwenShape);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), 0, bytes)
    }
    pub(super) fn admit(&self, t: usize, weights: &[&DeviceBuffer<'_>], ws: &NativeBatchWorkspace<'_>) -> Result<()> {
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        ws.validate_context(self.context)?;
        for (i, b) in self.buffers.iter().enumerate() {
            let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
            self.admit_buffer(i, b, (weights, ws))?;
        }
        Ok(())
    }
    /// Buffer `i` is a valid span that overlaps no earlier buffer, no weight and nothing the workspace owns.
    fn admit_buffer(
        &self,
        i: usize,
        b: &DeviceBuffer<'_>,
        (weights, ws): (&[&DeviceBuffer<'_>], &NativeBatchWorkspace<'_>),
    ) -> Result<()> {
        let h = self.handle(i, b.len())?;
        ws.reject_alias(h, b.len())?;
        for other in self.buffers[..i].iter().flatten() {
            if h.overlaps(b.len(), other.handle.ok_or(Error::ContextPoisoned)?, other.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.reject_weight_overlaps((h, b.len()), weights, ws)
    }
    /// No weight belongs to another context, overlaps the span `(h, len)` or overlaps the workspace.
    fn reject_weight_overlaps(
        &self,
        (h, len): (ffi::BufferHandle, usize),
        weights: &[&DeviceBuffer<'_>],
        ws: &NativeBatchWorkspace<'_>,
    ) -> Result<()> {
        for w in weights {
            if !std::ptr::eq(w.context, self.context) {
                return Err(Error::ContextMismatch);
            }
            let wh = w.handle.ok_or(Error::ContextPoisoned)?;
            if h.overlaps(len, wh, w.len()) {
                return Err(Error::OutputAliasesInput);
            }
            ws.reject_alias(wh, w.len())?;
        }
        Ok(())
    }
    pub(super) fn weight(
        &self,
        w: &DeviceBuffer<'_>,
        n: usize,
        k: usize,
        kind: Option<QsaNativeKind>,
    ) -> Result<ffi::BufferHandle> {
        let bytes = QsaWidths::matrix_bytes(kind, n, k);
        if !std::ptr::eq(w.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if w.len() != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = w.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 2)?;
        Ok(h)
    }
    pub(super) fn upload(&mut self, slot: usize, values: &[f32]) -> Result<()> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidDriverValue("QSA native finite input"));
        }
        let result = self.buffers[slot].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &encoded(values)?);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Copies the span to `bytes` and drains; an uncertain readback poisons the context and leaks `bytes`.
    fn read_back(&mut self, handle: ffi::BufferHandle, mut bytes: Vec<u8>) -> Result<Vec<u8>> {
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(handle, &mut bytes);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop).map(|()| unreachable!("uncertain readback remains primary"));
        }
        combine(combine(copy, sync), pop)?;
        Ok(bytes)
    }
    pub(super) fn download(&mut self, t: usize, n: usize) -> Result<Box<[f32]>> {
        let size = t * n * 4;
        let handle = self.handle(6, size)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|_| Error::HostAllocation)?;
        bytes.resize(size, 0);
        let bytes = self.read_back(handle, bytes)?;
        let mut values = Vec::new();
        values.try_reserve_exact(t * n).map_err(|_| Error::HostAllocation)?;
        values.extend(bytes.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)));
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("QSA native projection"));
        }
        Ok(values.into_boxed_slice())
    }
}

/// The per-buffer sizes at `capacity` rows and the dequant asset; the sealed assets, the poison state and the
/// budget (buffers plus reserve) are admitted before anything is allocated.
fn admit_capacity<'c>(
    context: &Context<'c>,
    widths: QsaWidths,
    capacity: usize,
) -> Result<([usize; 8], &'static [u8])> {
    let sizes = batch_sizes::buffer_sizes(widths, capacity).ok_or(Error::BudgetExceeded)?;
    // Source-only asset refuses before allocations; no fake dequant producer.
    let dequant_ptx = DEQUANT_PTX.ok_or(Error::InvalidDriverValue("QSA native dequant unsealed"))?;
    if PTX.starts_with(b"// UNSEALED") {
        return Err(Error::InvalidDriverValue("QSA native asset unsealed"));
    }
    if context.is_poisoned() {
        return Err(Error::ContextPoisoned);
    }
    admit_budget(context, &sizes)?;
    Ok((sizes, dequant_ptx))
}

/// The buffers plus the reserve fit the context budget and the free device memory.
fn admit_budget(context: &Context<'_>, sizes: &[usize; 8]) -> Result<()> {
    let required = sizes
        .iter()
        .try_fold(0usize, |sum, n| sum.checked_add(*n).ok_or(Error::BudgetExceeded))?
        .checked_add(RESERVE)
        .ok_or(Error::BudgetExceeded)?;
    if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes())
        || context.memory_info()?.0 < required
    {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
