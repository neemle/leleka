//! Edge and readout handles of a GDN chunk row, and the `prefill_gdn_mirror` switch for reusing the resident mirror.
//! A `ChunkReadout` frees its device buffer on drop; it can be consumed only by the chain that owns its scope.

use super::{
    Cell, ChunkEdge, ChunkReadout, Context, DeviceBuffer, Error, GdnChunkMicro, GdnChunkRow, Rc, Result, VALUES,
    driver_error, validate_values,
};

pub(super) fn mirror_reuse_enabled() -> bool {
    crate::settings::process().kv.prefill_gdn_mirror
}
impl ChunkEdge {
    pub(in crate::qwen_forward) fn into_parts(
        self,
    ) -> (GdnChunkRow, Option<Rc<super::super::verification::VerifiedRow>>) {
        (self.row, self.verified)
    }
    pub(in crate::qwen_forward) fn into_row(self) -> GdnChunkRow {
        self.row
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn micro_rows(micro: &GdnChunkMicro) -> Result<Vec<GdnChunkRow>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(micro.len()).map_err(|_| Error::InputAllocation)?;
    for local in 0..micro.len() {
        rows.push(micro.row(local)?.clone());
    }
    Ok(rows)
}
impl<'ctx> ChunkReadout<'ctx> {
    pub(in super::super) fn into_parts(
        mut self,
        context: &Context<'_>,
        failed: &Rc<Cell<bool>>,
        row: &GdnChunkRow,
        scope: &Rc<()>,
    ) -> Result<(DeviceBuffer<'ctx>, Box<[f32]>)> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.same_owner(context, failed, scope) || !row.matches_readout(&self.row, self.identity) {
            return Err(Error::IdentityMismatch);
        }
        if self.buffer.as_ref().is_none_or(|b| b.len() != VALUES * 4) {
            return Err(Error::InvalidDimension);
        }
        validate_values(self.values.as_deref().ok_or(Error::IdentityMismatch)?, VALUES)?;
        Ok((self.buffer.take().ok_or(Error::IdentityMismatch)?, self.values.take().ok_or(Error::IdentityMismatch)?))
    }

    fn same_owner(&self, context: &Context<'_>, failed: &Rc<Cell<bool>>, scope: &Rc<()>) -> bool {
        std::ptr::eq(self.context, context) && Rc::ptr_eq(&self.failed, failed) && Rc::ptr_eq(&self.scope, scope)
    }
}
impl Drop for ChunkReadout<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let cleanup = if let Some(owner) = &self.verification {
                owner
                    .try_borrow_mut()
                    .map_err(|_| Error::IdentityMismatch)
                    .and_then(|mut owner| owner.put_readout(buffer))
            } else {
                buffer.release().map_err(driver_error)
            };
            if cleanup.is_err() {
                self.failed.set(true);
            }
        }
    }
}
