//! The OriginalQsaResidentIndex owner: allocates and zero-fills its device image, validates context and checkpoints,
//! takes checkpoints (also several fenced at once) from a pooled buffer, and restores one.

use super::{
    CHECKPOINT_BYTES, Cell, Context, Coverage, DeviceBuffer, Error, NativeBatchWorkspace, Origin,
    OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, RESERVE, Rc, RefCell, Result, Saved, Transfer, combine, ffi,
    image_bytes, sizes,
};
use leleka_context::geometry::QsaGeometry;

impl<'ctx> OriginalQsaResidentIndex<'ctx> {
    pub fn device_bytes(geometry: QsaGeometry) -> usize {
        image_bytes(geometry)
    }
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let n = image_bytes(context.serving_geometry()).checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(n).is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < n
        {
            return Err(Error::BudgetExceeded);
        }
        let mut s = Self::empty(context);
        if let Err(e) = s.init_image() {
            return combine(Err(e), s.close());
        }
        Ok(s)
    }
    fn empty(context: &'ctx Context<'ctx>) -> Self {
        Self {
            context,
            origin: Rc::new(Origin),
            epoch: 0,
            coverage: Rc::new(Coverage { end: Cell::new(0) }),
            end: 0,
            image: std::array::from_fn(|_| None),
            copy: None,
            failed: false,
            in_flight: false,
            unpublished: false,
            pool: Rc::new(RefCell::new(Vec::new())),
        }
    }
    fn init_image(&mut self) -> Result<()> {
        let context = self.context;
        self.copy = Some(Transfer::new()?);
        // One-time bounded initialization, never a whole host index image. Each
        // upload owns its actual staging until completion; no 33MiB host allocation.
        let zero = [0u8; 65536];
        for (i, n) in [sizes(context.serving_geometry())[0], 1536, 512, 4].into_iter().enumerate() {
            self.image[i] = Some(context.allocate(n)?);
            let b = self.image[i].as_mut().ok_or(Error::ContextPoisoned)?;
            for offset in (0..n).step_by(zero.len()) {
                b.copy_from_range(offset, &zero[..(n - offset).min(zero.len())])
                    .map_err(|e| poison_unless_host_allocation(context, e))?;
            }
        }
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.image.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn next_position(&self) -> usize {
        self.end
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.validate()
    }
    pub(in super::super) fn validate(&self) -> Result<()> {
        if self.is_failed() || self.copy.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for (i, n) in [sizes(self.context.serving_geometry())[0], 1536, 512, 4].into_iter().enumerate() {
            let b = self.image[i].as_ref().ok_or(Error::ContextPoisoned)?;
            if !std::ptr::eq(b.context, self.context) || b.len() != n {
                return Err(Error::InvalidQwenShape);
            }
            b.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(n, 4)?;
        }
        Ok(())
    }
    pub fn validate_checkpoint(&self, s: &OriginalQsaIndexCheckpoint<'ctx>) -> Result<()> {
        self.validate()?;
        if !Rc::ptr_eq(&self.origin, &s.0.origin)
            || self.epoch != s.0.epoch
            || s.0.end > s.0.coverage.end.get()
            || s.0.end > self.context.serving_geometry().cells()
            || !std::ptr::eq(self.context, s.0.bytes.context)
            || s.0.bytes.len() != CHECKPOINT_BYTES
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub(in super::super) fn h(&self, i: usize, o: usize, n: usize) -> Result<ffi::BufferHandle> {
        let b = self.image[i].as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), o, n)
    }
    pub(in super::super) fn copy_ranges(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        ranges: &[(ffi::BufferHandle, ffi::BufferHandle, usize)],
    ) -> Result<()> {
        self.validate()?;
        ws.validate_context(self.context)?;
        let copies = Self::copy_addresses(ranges)?;
        let result = self.copy.as_ref().ok_or(Error::ContextPoisoned)?.copy(self.context, ws, &copies);
        if result.is_err() {
            self.failed = true
        }
        result
    }
    /// The `(source, destination, bytes)` device addresses of the ranges, each non-empty, in bounds and disjoint.
    fn copy_addresses(ranges: &[(ffi::BufferHandle, ffi::BufferHandle, usize)]) -> Result<Vec<(u64, u64, usize)>> {
        let mut copies = Vec::new();
        copies.try_reserve_exact(ranges.len()).map_err(|_| Error::HostAllocation)?;
        for (src, dst, n) in ranges {
            if *n == 0 || src.overlaps(*n, *dst, *n) {
                return Err(Error::OutputAliasesInput);
            }
            src.validate_projection_extent(*n, 1)?;
            dst.validate_projection_extent(*n, 1)?;
            copies.push((src.qwen_address(), dst.qwen_address(), *n));
        }
        Ok(copies)
    }
    pub fn checkpoint(&mut self, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        self.validate()?;
        if self.in_flight || self.unpublished {
            return Err(Error::InvalidQwenShape);
        }
        self.save(ws)
    }
    /// A checkpoint buffer: a pooled one, else a new allocation under the usual admission.
    pub(super) fn checkpoint_buffer(&self) -> Result<DeviceBuffer<'ctx>> {
        if let Some(b) = self.pool.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?.pop() {
            if std::ptr::eq(b.context, self.context) && b.len() == CHECKPOINT_BYTES && b.handle.is_some() {
                return Ok(b);
            }
            let _ = b.release();
        }
        let n = CHECKPOINT_BYTES + RESERVE;
        if self.context.allocated_bytes().checked_add(n).is_none_or(|x| x > self.context.budget_bytes())
            || self.context.memory_info()?.0 < n
        {
            return Err(Error::BudgetExceeded);
        }
        self.context.allocate(CHECKPOINT_BYTES)
    }
    /// The four checkpoint copies of the current image into `h` (index image -> checkpoint bytes).
    pub(super) fn save_ranges(
        &self,
        h: ffi::BufferHandle,
    ) -> Result<[(ffi::BufferHandle, ffi::BufferHandle, usize); 4]> {
        Ok([
            (self.h(1, 0, 1536)?, h.checked_subspan(CHECKPOINT_BYTES, 0, 1536)?, 1536),
            (self.h(2, 0, 512)?, h.checked_subspan(CHECKPOINT_BYTES, 1536, 512)?, 512),
            (self.h(0, self.end / 4 * 512, 512)?, h.checked_subspan(CHECKPOINT_BYTES, 2048, 512)?, 512),
            (self.h(3, 0, 4)?, h.checked_subspan(CHECKPOINT_BYTES, 2560, 4)?, 4),
        ])
    }
    pub(super) fn saved(&self, b: DeviceBuffer<'ctx>) -> OriginalQsaIndexCheckpoint<'ctx> {
        OriginalQsaIndexCheckpoint(Rc::new(Saved {
            origin: self.origin.clone(),
            epoch: self.epoch,
            coverage: self.coverage.clone(),
            end: self.end,
            bytes: b,
            pool: Rc::downgrade(&self.pool),
        }))
    }
    pub(in super::super) fn save(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        let b = self.checkpoint_buffer()?;
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        let op = self.save_ranges(h).and_then(|ranges| self.copy_ranges(ws, &ranges));
        if let Err(e) = op {
            if self.context.is_poisoned() {
                std::mem::forget(b)
            } else {
                let _ = b.release();
            }
            return Err(e);
        }
        Ok(self.saved(b))
    }
    /// `checkpoint` of several committed images at once, AFTER the caller fenced every writer of them (the verifier's
    /// commit event): one stream-ordered batch of copies and one stream drain, without the context-wide synchronize a
    /// lone checkpoint makes (that waited for the adaptive expert swaps and the draft too). Same bytes as `checkpoint`.
    pub(crate) fn checkpoint_fenced_all(
        indices: &mut [&mut OriginalQsaResidentIndex<'ctx>],
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Vec<OriginalQsaIndexCheckpoint<'ctx>>> {
        let first = Self::fenced_context(indices, ws)?;
        let mut buffers: Vec<DeviceBuffer<'ctx>> = Vec::new();
        buffers.try_reserve_exact(indices.len()).map_err(|_| Error::HostAllocation)?;
        let mut copies = Vec::new();
        copies.try_reserve_exact(4 * indices.len()).map_err(|_| Error::HostAllocation)?;
        let staged = Self::stage_fenced(indices, &mut buffers, &mut copies);
        let copied = staged
            .and_then(|()| indices[0].copy.as_ref().ok_or(Error::ContextPoisoned)?.copy_fenced(first, ws, &copies));
        if let Err(e) = copied {
            for i in indices.iter_mut() {
                i.failed = true
            }
            Self::release_fenced(first, buffers);
            return Err(e);
        }
        Ok(indices.iter().zip(buffers).map(|(i, b)| i.saved(b)).collect())
    }
    /// The shared context of idle, valid indices that a fenced checkpoint may copy.
    fn fenced_context(
        indices: &[&mut OriginalQsaResidentIndex<'ctx>],
        ws: &NativeBatchWorkspace<'ctx>,
    ) -> Result<&'ctx Context<'ctx>> {
        let first = indices.first().ok_or(Error::InvalidQwenShape)?.context;
        for i in indices.iter() {
            i.validate()?;
            if !std::ptr::eq(i.context, first) {
                return Err(Error::ContextMismatch);
            }
            if i.in_flight || i.unpublished {
                return Err(Error::InvalidQwenShape);
            }
        }
        ws.validate_context(first)?;
        Ok(first)
    }
    /// A checkpoint buffer per index and the copies that fill them.
    fn stage_fenced(
        indices: &[&mut OriginalQsaResidentIndex<'ctx>],
        buffers: &mut Vec<DeviceBuffer<'ctx>>,
        copies: &mut Vec<(u64, u64, usize)>,
    ) -> Result<()> {
        for i in indices.iter() {
            let b = i.checkpoint_buffer()?;
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            buffers.push(b);
            for (src, dst, n) in i.save_ranges(h)? {
                if n == 0 || src.overlaps(n, dst, n) {
                    return Err(Error::OutputAliasesInput);
                }
                src.validate_projection_extent(n, 1)?;
                dst.validate_projection_extent(n, 1)?;
                copies.push((src.qwen_address(), dst.qwen_address(), n));
            }
        }
        Ok(())
    }
    fn release_fenced(first: &Context<'_>, buffers: Vec<DeviceBuffer<'ctx>>) {
        for b in buffers {
            if first.is_poisoned() {
                std::mem::forget(b)
            } else {
                let _ = b.release();
            }
        }
    }
    pub fn restore(&mut self, ws: &mut NativeBatchWorkspace<'ctx>, s: &OriginalQsaIndexCheckpoint<'ctx>) -> Result<()> {
        if self.in_flight {
            return Err(Error::InvalidQwenShape);
        }
        self.restore_private(ws, s)
    }
}
/// Poison the context unless `e` is a host allocation failure (no device state was touched); `e` passes through.
pub(super) fn poison_unless_host_allocation(context: &Context<'_>, e: Error) -> Error {
    if !matches!(e, Error::HostAllocation) {
        context.poison();
        context.retain_driver();
    }
    e
}
