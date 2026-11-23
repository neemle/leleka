//! The QSA prompt index workspace owner: sizes, budget and sealed-asset admission, buffer allocation, weight and
//! overlap checks, input upload, and the public append_select entries for prompt rows and a single decode row.

use super::{
    CAP, Context, DECODE_POSTOPS, DeviceBuffer, Error, INDEX, Module, NativeBatchWorkspace, POSTOPS, QsaChunkRows,
    QsaIndexPrior, QsaPromptIndexWorkspace, QsaPromptSelection, RESERVE, Result, SELECT, SelectRequest, encode, ffi,
    max_blocks, sizes,
};
use leleka_context::geometry::QsaGeometry;

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_capacity(context, 64)
    }
    pub(super) fn new_capacity(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = capacity_sizes(context.serving_geometry(), capacity)?;
        let output_bytes = capacity * (512 * 2 + 6144 + CAP + 4) * 4;
        check_assets_sealed()?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        check_peak_budget(context, &sizes, output_bytes)?;
        let buffers = std::array::from_fn(|_| None);
        let mut owner = Self { capacity, sizes, context, buffers, module: None, late: None, failed: false };
        if let Err(primary) = owner.init_resources(output_bytes) {
            let _ = owner.close();
            return Err(primary);
        }
        Ok(owner)
    }
    /// Allocates every buffer, loads the kernel module under the context guard and re-checks the free memory.
    fn init_resources(&mut self, output_bytes: usize) -> Result<()> {
        let context = self.context;
        for (i, n) in self.sizes.into_iter().enumerate() {
            self.buffers[i] = Some(context.allocate(n)?);
        }
        let g = context.enter().map_err(|error| {
            self.failed = true;
            context.poison();
            context.retain_driver();
            error
        })?;
        let loaded = Module::load(INDEX, SELECT, POSTOPS, DECODE_POSTOPS);
        let pop = g.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        self.module = Some(loaded?);
        pop?;
        if context.memory_info()?.0 < output_bytes + RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub fn prompt_device_bytes(geometry: QsaGeometry, capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let s = sizes(geometry);
        Ok(s[0]
            + s[1]
            + s[2]
            + s[3]
            + 8
            + 64
            + capacity * (128 + 12288 + 512) * 4
            + capacity.min(256) * max_blocks(geometry) * 4)
    }
    pub fn prompt_output_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(capacity * (512 * 2 + 6144 + CAP + 4) * 4)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn handle(&self, i: usize, n: usize) -> Result<ffi::BufferHandle> {
        let b = self.buffers.get(i).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)?;
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(b.context, self.context) || b.len() != self.sizes[i] || n == 0 || n > b.len() {
            return Err(Error::InvalidQwenShape);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), 0, n)
    }
    pub(super) fn upload(&mut self, i: usize, v: &[f32]) -> Result<()> {
        let bytes = encode(v)?;
        let result = self.buffers[i].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &bytes);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    pub(super) fn weights(
        &self,
        weights: [&DeviceBuffer<'_>; 4],
        ws: &NativeBatchWorkspace<'_>,
    ) -> Result<[ffi::BufferHandle; 4]> {
        ws.validate_context(self.context)?;
        let mut out = [self.handle(10, 4)?; 4];
        for (i, w) in weights.into_iter().enumerate() {
            let n = if i < 2 { 256 } else { 128 } * 4;
            out[i] = self.weight_handle(w, n)?;
            ws.reject_alias(out[i], n)?;
            self.clear_of_buffers(ws, out[i], n)?;
        }
        Ok(out)
    }
    /// The weight must belong to this context, have exactly `n` bytes and a valid extent.
    fn weight_handle(&self, w: &DeviceBuffer<'_>, n: usize) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(w.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if w.len() != n {
            return Err(Error::InvalidQwenShape);
        }
        let h = w.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(n, 4)?;
        Ok(h)
    }
    /// A weight span must not overlap any workspace buffer, nor may two workspace buffers overlap each other.
    fn clear_of_buffers(&self, ws: &NativeBatchWorkspace<'_>, weight: ffi::BufferHandle, n: usize) -> Result<()> {
        for (j, b) in self.buffers.iter().enumerate() {
            let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
            let h = self.handle(j, b.len())?;
            ws.reject_alias(h, b.len())?;
            if h.overlaps(b.len(), weight, n) {
                return Err(Error::OutputAliasesInput);
            }
            for earlier in self.buffers[..j].iter().flatten() {
                if h.overlaps(b.len(), earlier.handle.ok_or(Error::ContextPoisoned)?, earlier.len()) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    /// Appends `rows` to the index after the closed original fixed QSA geometry and the genuine `prior` image, and
    /// selects the blocks of every row.
    pub fn append_select<'lease>(
        &'lease mut self,
        prior: QsaIndexPrior<'_>,
        rows: QsaChunkRows<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<QsaPromptSelection<'lease, 'ctx>> {
        self.append_select_inner(SelectRequest { prior, rows, is_decode: false }, weights, ws)
    }
    /// T1 Original decode index: scalar native append and FP32 warp scores; `rows` must hold exactly one row.
    pub fn append_select_decode<'lease>(
        &'lease mut self,
        prior: QsaIndexPrior<'_>,
        rows: QsaChunkRows<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<QsaPromptSelection<'lease, 'ctx>> {
        self.append_select_inner(SelectRequest { prior, rows, is_decode: true }, weights, ws)
    }
}

/// Buffer sizes for a workspace of `capacity` rows.
fn capacity_sizes(geometry: QsaGeometry, capacity: usize) -> Result<[usize; 11]> {
    let mut sizes = sizes(geometry);
    for i in [4, 7, 8] {
        sizes[i] = (sizes[i] / 64).checked_mul(capacity).ok_or(Error::BudgetExceeded)?;
    }
    sizes[9] = capacity.min(256) * max_blocks(geometry) * 4;
    Ok(sizes)
}

fn check_assets_sealed() -> Result<()> {
    if INDEX.starts_with(b"// UNSEALED")
        || SELECT.starts_with(b"// UNSEALED")
        || POSTOPS.starts_with(b"// UNSEALED")
        || DECODE_POSTOPS.starts_with(b"// UNSEALED")
    {
        return Err(Error::InvalidDriverValue("QSA index assets unsealed"));
    }
    Ok(())
}

/// The workspace plus its outputs and reserve must fit the context budget and the free device memory.
fn check_peak_budget(context: &Context<'_>, sizes: &[usize; 11], output_bytes: usize) -> Result<()> {
    let peak = sizes
        .iter()
        .try_fold(0usize, |sum, n| sum.checked_add(*n).ok_or(Error::BudgetExceeded))?
        .checked_add(output_bytes + RESERVE)
        .ok_or(Error::BudgetExceeded)?;
    if context.allocated_bytes().checked_add(peak).is_none_or(|n| n > context.budget_bytes())
        || context.memory_info()?.0 < peak
    {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
