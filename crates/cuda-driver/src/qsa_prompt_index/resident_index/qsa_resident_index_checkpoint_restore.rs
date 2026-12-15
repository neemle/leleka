//! Restore, reset and close of the resident QSA index, the window-state read/write used to undo a verifier window,
//! and the prefix-cache export/import of pooled key rows plus a checkpoint tail (Placement swaps in the image).

use super::original_qsa_resident_index::poison_unless_host_allocation;
use super::{
    CHECKPOINT_BYTES, Cell, Coverage, DeviceBuffer, Error, NativeBatchWorkspace, OriginalQsaIndexCheckpoint,
    OriginalQsaResidentIndex, QsaPromptIndexWorkspace, Rc, Result, Saved, combine, sizes,
};

/// The resident image swapped into a prompt-index workspace for the length of a run; dropping it swaps both back.
struct Placement<'a, 'ctx> {
    owner: &'a mut OriginalQsaResidentIndex<'ctx>,
    workspace: &'a mut QsaPromptIndexWorkspace<'ctx>,
    sizes: [usize; 4],
}
impl Drop for Placement<'_, '_> {
    fn drop(&mut self) {
        for i in 0..4 {
            std::mem::swap(&mut self.owner.image[i], &mut self.workspace.buffers[i]);
            self.workspace.sizes[i] = self.sizes[i];
        }
        if self.workspace.is_failed() {
            self.owner.failed = true
        }
    }
}
impl<'ctx> OriginalQsaResidentIndex<'ctx> {
    pub(in super::super) fn restore_private(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        s: &OriginalQsaIndexCheckpoint<'ctx>,
    ) -> Result<()> {
        self.validate_checkpoint(s)?;
        let h = s.0.bytes.handle.ok_or(Error::ContextPoisoned)?;
        let ranges = self.checkpoint_ranges(h, s.0.end)?;
        self.copy_ranges(ws, &ranges)?;
        self.coverage.end.set(self.coverage.end.get().min(s.0.end));
        self.coverage = Rc::new(Coverage { end: Cell::new(s.0.end) });
        self.end = s.0.end;
        self.unpublished = false;
        Ok(())
    }
    /// The four `(checkpoint piece, image piece, bytes)` copies that restore an image at position `end` from `h`.
    fn checkpoint_ranges(
        &self,
        h: crate::ffi::BufferHandle,
        end: usize,
    ) -> Result<[(crate::ffi::BufferHandle, crate::ffi::BufferHandle, usize); 4]> {
        Ok([
            (h.checked_subspan(CHECKPOINT_BYTES, 0, 1536)?, self.h(1, 0, 1536)?, 1536),
            (h.checked_subspan(CHECKPOINT_BYTES, 1536, 512)?, self.h(2, 0, 512)?, 512),
            (h.checked_subspan(CHECKPOINT_BYTES, 2048, 512)?, self.h(0, end / 4 * 512, 512)?, 512),
            (h.checked_subspan(CHECKPOINT_BYTES, 2560, 4)?, self.h(3, 0, 4)?, 4),
        ])
    }
    pub(in super::super) fn placed<R>(
        &mut self,
        w: &mut QsaPromptIndexWorkspace<'ctx>,
        f: impl FnOnce(&mut QsaPromptIndexWorkspace<'ctx>) -> Result<R>,
    ) -> Result<R> {
        self.validate()?;
        if !std::ptr::eq(self.context, w.context) {
            return Err(Error::ContextMismatch);
        }
        let image_sizes = [sizes(self.context.serving_geometry())[0], 1536, 512, 4];
        let sizes = std::array::from_fn(|i| w.sizes[i]);
        for (i, (image, buffer)) in self.image.iter_mut().zip(w.buffers.iter_mut()).enumerate() {
            std::mem::swap(image, buffer);
            w.sizes[i] = image_sizes[i];
        }
        let placement = Placement { owner: self, workspace: w, sizes };
        f(&mut *placement.workspace)
    }
    pub fn reset(&mut self, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<()> {
        self.validate()?;
        if self.in_flight {
            return Err(Error::InvalidQwenShape);
        }
        ws.validate_context(self.context)?;
        let epoch = self.epoch.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let zero = [0u8; 1536];
        for b in self.image[1..].iter_mut().flatten() {
            let n = b.len();
            b.copy_from(&zero[..n]).map_err(|e| poison_unless_host_allocation(self.context, e))?;
        }
        let first = self.image[0].as_mut().ok_or(Error::ContextPoisoned)?;
        first.copy_from_range(0, &zero[..512]).map_err(|e| poison_unless_host_allocation(self.context, e))?;
        self.coverage.end.set(0);
        self.coverage = Rc::new(Coverage { end: Cell::new(0) });
        self.end = 0;
        self.epoch = epoch;
        self.unpublished = false;
        Ok(())
    }
    pub(in super::super) fn provisional_end(&mut self, end: usize) {
        self.end = end;
        self.coverage.end.set(end);
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let result = self.drain_pool(Ok(()));
        let result = self.drop_copy(result);
        self.release_image(result)
    }
    /// Releases the pooled checkpoint buffers (leaked on a poisoned context) into `result`.
    fn drain_pool(&self, mut result: Result<()>) -> Result<()> {
        if let Ok(mut pool) = self.pool.try_borrow_mut() {
            for b in pool.drain(..) {
                if self.context.is_poisoned() { std::mem::forget(b) } else { result = combine(result, b.release()) }
            }
        }
        result
    }
    /// Drops the copy program; one that may still be in use is leaked and replaces `result` with the poison error.
    fn drop_copy(&mut self, mut result: Result<()>) -> Result<()> {
        if let Some(m) = self.copy.take() {
            if self.context.is_poisoned() || self.in_flight {
                std::mem::forget(m);
                result = Err(Error::ContextPoisoned)
            } else {
                drop(m)
            }
        }
        result
    }
    /// Releases the four image buffers (leaked when they may still be in use) into `result`.
    fn release_image(&mut self, mut result: Result<()>) -> Result<()> {
        for b in &mut self.image {
            if let Some(b) = b.take() {
                if self.context.is_poisoned() || self.in_flight {
                    std::mem::forget(b);
                    result = combine(result, Err(Error::ContextPoisoned))
                } else {
                    result = combine(result, b.release())
                }
            }
        }
        result
    }
}
/// The part of the image a verifier window can disturb and the accepted-prefix graph does not put back (a checkpoint's
/// four pieces): the tail, `dead`, the pooled row of the block in progress (`end / 4`, the spare) and the block
/// position. Read before a window and written back to undo it (`OriginalVerifyQsaJournal::discard_window`); the device
/// must be idle.
impl<'ctx> OriginalQsaResidentIndex<'ctx> {
    pub(crate) const WINDOW_STATE_BYTES: usize = CHECKPOINT_BYTES;
    pub(crate) fn read_window_state(&self, out: &mut [u8]) -> Result<()> {
        self.validate()?;
        if out.len() != CHECKPOINT_BYTES {
            return Err(Error::InvalidSize);
        }
        let (tail, rest) = out.split_at_mut(1536);
        let (dead, rest) = rest.split_at_mut(512);
        let (row, block) = rest.split_at_mut(512);
        self.image[1].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(0, tail)?;
        self.image[2].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(0, dead)?;
        self.image[0].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(self.end / 4 * 512, row)?;
        self.image[3].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(0, block)
    }
    pub(crate) fn write_window_state(&mut self, bytes: &[u8]) -> Result<()> {
        self.validate()?;
        if bytes.len() != CHECKPOINT_BYTES {
            return Err(Error::InvalidSize);
        }
        let result = self.write_window_pieces(bytes, self.end / 4 * 512);
        if result.is_err() {
            self.failed = true
        }
        result
    }
    /// Writes the four pieces of a window state; the pooled row goes to byte offset `at`.
    fn write_window_pieces(&mut self, bytes: &[u8], at: usize) -> Result<()> {
        self.image[1].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &bytes[..1536])?;
        self.image[2].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &bytes[1536..2048])?;
        self.image[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(at, &bytes[2048..2560])?;
        self.image[3].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &bytes[2560..])
    }
}
impl Drop for OriginalQsaResidentIndex<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
/// Prefix-cache transfer of the index image: the pooled key rows (512 B per 4-cell block)
/// below the checkpoint's end are plain device bytes, and the checkpoint carries the rest (the running pooling state
/// and the tail row). A parked prefix is therefore `rows` bytes plus `CHECKPOINT_BYTES` of tail, and importing one
/// mints a checkpoint of THIS image's lineage (a parked one belongs to no lineage).
impl<'ctx> OriginalQsaResidentIndex<'ctx> {
    /// Bytes of one pooled key row (four cells).
    pub const ROW_BYTES: usize = 512;
    /// Bytes of a checkpoint's tail (`export_tail`).
    pub const TAIL_BYTES: usize = CHECKPOINT_BYTES;
    /// Copy the pooled key rows `first_row..first_row + rows` (all below the current end / 4) to the host.
    pub fn export_rows(&self, first_row: usize, rows: usize, out: &mut Vec<u8>) -> Result<()> {
        self.check_export(first_row, rows)?;
        out.clear();
        {
            let _p = crate::host_profile::span("export.index_alloc");
            out.try_reserve_exact(rows * Self::ROW_BYTES).map_err(|_| Error::HostAllocation)?;
            out.resize(rows * Self::ROW_BYTES, 0);
        }
        let _p = crate::host_profile::span("export.index_copy");
        self.image[0].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(first_row * Self::ROW_BYTES, out)
    }
    /// The image is settled and the rows lie below the current end / 4.
    fn check_export(&self, first_row: usize, rows: usize) -> Result<()> {
        self.validate()?;
        if self.in_flight || self.unpublished {
            return Err(Error::InvalidQwenShape);
        }
        if rows == 0 || first_row.checked_add(rows).is_none_or(|e| e > self.end / 4) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// `export_rows` that takes the device read's own staging as the result instead of zero filling `out` and copying
    /// the staging into it: the same bytes, one allocation, one zero fill and one copy fewer. `out` is replaced.
    pub fn export_rows_fast(&self, first_row: usize, rows: usize, out: &mut Vec<u8>) -> Result<()> {
        self.check_export(first_row, rows)?;
        let _p = crate::host_profile::span("export.index_copy_fast");
        *out = self.image[0]
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .copy_to_range_owned(first_row * Self::ROW_BYTES, rows * Self::ROW_BYTES)?;
        Ok(())
    }
    /// The bytes of a checkpoint of this lineage: everything `import` needs besides the rows below its end.
    pub fn export_tail(&self, s: &OriginalQsaIndexCheckpoint<'ctx>) -> Result<Vec<u8>> {
        self.validate()?;
        self.validate_checkpoint(s)?;
        let mut out = vec![0u8; CHECKPOINT_BYTES];
        s.0.bytes.copy_to_range(0, &mut out)?;
        Ok(out)
    }
    /// Write the parked spans `(first_row, bytes)` and the tail `tail` (exported at position `end`), set the image's
    /// end and return a fresh checkpoint of it. The rows below `end / 4` that no span names must already hold the
    /// prefix.
    pub fn import(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        spans: &[(usize, &[u8])],
        tail: &[u8],
        end: usize,
    ) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        self.validate_import(spans, tail, end)?;
        for (first, bytes) in spans {
            self.image[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(first * Self::ROW_BYTES, bytes)?;
        }
        let b = self.parked_tail(tail)?;
        let parked = OriginalQsaIndexCheckpoint(Rc::new(Saved {
            origin: self.origin.clone(),
            epoch: self.epoch,
            coverage: Rc::new(Coverage { end: Cell::new(end) }),
            end,
            bytes: b,
            pool: Rc::downgrade(&self.pool),
        }));
        self.restore_private(ws, &parked)?;
        drop(parked);
        self.save(ws)
    }
    fn validate_import(&self, spans: &[(usize, &[u8])], tail: &[u8], end: usize) -> Result<()> {
        self.validate()?;
        if self.in_flight {
            return Err(Error::InvalidQwenShape);
        }
        if tail.len() != CHECKPOINT_BYTES || end > self.context.serving_geometry().cells() {
            return Err(Error::InvalidQwenShape);
        }
        for (first, bytes) in spans {
            if bytes.is_empty()
                || bytes.len() % Self::ROW_BYTES != 0
                || first.checked_add(bytes.len() / Self::ROW_BYTES).is_none_or(|e| e > end / 4)
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    /// A checkpoint buffer holding the parked `tail`; released (or leaked on a poisoned context) when the upload fails.
    fn parked_tail(&self, tail: &[u8]) -> Result<DeviceBuffer<'ctx>> {
        let mut b = self.checkpoint_buffer()?;
        if let Err(e) = b.copy_from(tail) {
            if self.context.is_poisoned() {
                std::mem::forget(b)
            } else {
                let _ = b.release();
            }
            return Err(e);
        }
        Ok(b)
    }
}
