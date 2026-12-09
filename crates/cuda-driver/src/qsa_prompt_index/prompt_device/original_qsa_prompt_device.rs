//! Construction and admission of the Original QSA prompt device: device byte budget for a capacity, resource
//! allocation, ownership checks of weight buffers, and the admission that all spans are disjoint.

use super::device_phases::{check_assets, index_for};
use super::{
    Context, DeviceBuffer, Error, NativeBatchWorkspace, OriginalDeviceGrRead, OriginalQsaPromptDevice,
    OriginalQsaPromptWeights, QsaNativePacking, QsaPromptIndexWorkspace, RESERVE, Result, SCRATCH, ffi, max_blocks,
    sizes,
};
use leleka_context::geometry::QsaGeometry;

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub fn device_bytes(geometry: QsaGeometry, capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        // Only real index images and a <=256 score tile persist. All row
        // projection/normalized/IDs/attn/Out payloads are actual arena spans.
        (SCRATCH
            + {
                let z = sizes(geometry);
                z[0] + z[1] + z[2] + z[3]
            }
            + 5 * 4
            + 64)
            .checked_add(capacity.min(256) * max_blocks(geometry) * 4)
            .and_then(|x| x.checked_add(capacity * 16))
            .ok_or(Error::BudgetExceeded)
    }
    pub(super) fn new(context: &'ctx Context<'ctx>, capacity: usize, packing: QsaNativePacking) -> Result<Self> {
        let required = Self::device_bytes(context.serving_geometry(), capacity)?
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        check_assets()?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(required).is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let (sizes, index) = index_for(context, capacity);
        let blank = (None, None, None, None, None);
        let (scratch, steps, dequant, pack, gate) = blank;
        let mut owner =
            Self { context, capacity, packing, index: Some(index), scratch, steps, dequant, pack, gate, failed: false };
        if let Err(e) = owner.init_resources(sizes) {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.index.as_ref().is_none_or(QsaPromptIndexWorkspace::is_failed)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.index.as_ref().map_or(0, QsaPromptIndexWorkspace::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
            + self.steps.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(super) fn own(&self, b: &DeviceBuffer<'_>, bytes: usize, alignment: u64) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.len() != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, alignment)?;
        Ok(h)
    }
    pub(super) fn admit(
        &self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        w: &OriginalQsaPromptWeights<'_, 'ctx>,
        ws: &NativeBatchWorkspace<'_>,
    ) -> Result<([ffi::BufferHandle; 6], [ffi::BufferHandle; 4])> {
        self.check_admit_state(read, ws)?;
        let (matrices, sizes, norms) = self.weight_handles(w, ws)?;
        let all = self.resident_spans(read)?;
        Self::check_spans_disjoint(&all, ws, (&matrices, &sizes, &norms), self.widths().norm_sizes())?;
        Ok((matrices, norms))
    }
}
