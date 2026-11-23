//! Checkpoint side of the resident QSA index: the byte size of an index image, the pooled checkpoint buffer that
//! returns to its pool on drop, checkpoint accessors and validation, and the Context constructor of the index.

use super::{
    CHECKPOINT_BYTES, Context, DeviceBuffer, Error, OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, POOLED,
    Result, Saved, sizes,
};
use leleka_context::geometry::QsaGeometry;

pub(super) fn image_bytes(geometry: QsaGeometry) -> usize {
    sizes(geometry)[0] + 1536 + 512 + 4
}
impl Drop for Saved<'_> {
    fn drop(&mut self) {
        let Some(pool) = self.pool.upgrade() else { return };
        if self.bytes.context.is_poisoned() || self.bytes.len() != CHECKPOINT_BYTES {
            return;
        }
        let Ok(mut pool) = pool.try_borrow_mut() else { return };
        if pool.len() >= POOLED || pool.try_reserve(1).is_err() {
            return;
        }
        let Some(handle) = self.bytes.handle.take() else { return };
        // The allocation moves to the pool unchanged (still charged to the context); this owner no longer frees it.
        pool.push(DeviceBuffer {
            context: self.bytes.context,
            handle: Some(handle),
            bytes: self.bytes.bytes,
            _thread: std::marker::PhantomData,
            borrowed: false,
        });
    }
}
impl OriginalQsaIndexCheckpoint<'_> {
    pub fn next_position(&self) -> usize {
        self.0.end
    }
    pub fn device_bytes(&self) -> usize {
        CHECKPOINT_BYTES
    }
    pub fn validate_retained(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.0.bytes.context) {
            return Err(Error::ContextMismatch);
        }
        if self.0.bytes.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if self.0.end > context.serving_geometry().cells()
            || self.0.end > self.0.coverage.end.get()
            || self.0.bytes.len() != CHECKPOINT_BYTES
        {
            return Err(Error::InvalidQwenShape);
        }
        self.0.bytes.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(CHECKPOINT_BYTES, 4)
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_qsa_resident_index(&'ctx self) -> Result<OriginalQsaResidentIndex<'ctx>> {
        OriginalQsaResidentIndex::new(self)
    }
}
