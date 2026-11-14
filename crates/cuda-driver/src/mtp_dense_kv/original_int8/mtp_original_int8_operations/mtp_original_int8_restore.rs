//! Snapshot restore of the original MTP int8 ring: invalidates the current witness, writes the host pages the
//! previous witness lacked and rebuilds the modulo ring blocks on the device from the mapped pages.

use super::{
    Command, Error, HOST_OFFSETS, MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, PAGE_BYTES, Page, Rc, Result,
};

/// Whether the previous witness already holds this very page at index `p`.
fn page_shared(previous: Option<&MtpInt8Snapshot>, p: usize, page: &Rc<Page>) -> bool {
    previous.is_some_and(|old| p < old.0.end.div_ceil(4) && old.0.pages.get(p).is_some_and(|x| Rc::ptr_eq(x, page)))
}
impl<'ctx> MtpOriginalInt8<'ctx> {
    /// Restore real immutable host pages, then exact Original modulo ring blocks.
    /// The current witness is invalidated BEFORE any write; valid-end guards prevent
    /// O(1) future-backing pages from incorrectly skipping rematerialization.
    pub fn restore(&mut self, w: &mut NativeBatchWorkspace<'ctx>, s: &MtpInt8Snapshot) -> Result<()> {
        if !self.begin_restore(w, s)? {
            return Ok(());
        }
        let previous = self.current.take();
        if self.fully_resident()? {
            return self.restore_resident(s, previous.as_ref());
        }
        self.write_host_pages(s, previous.as_ref())?;
        let commands = self.restore_commands(s)?;
        if !commands.is_empty() {
            self.execute(w, commands)?;
        }
        self.current = Some(s.clone());
        Ok(())
    }
    /// Admit the restore and bump the generation; `false` when `s` is already the current witness.
    fn begin_restore(&mut self, w: &NativeBatchWorkspace<'ctx>, s: &MtpInt8Snapshot) -> Result<bool> {
        self.validate_snapshot(s)?;
        w.validate_context(self.context)?;
        self.generation = self.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        Ok(!self.current.as_ref().is_some_and(|old| Rc::ptr_eq(&old.0, &s.0)))
    }
    /// Canonical snapshots remain genuine; restore overwritten accepted pages
    /// to the same identity cells before publishing the restored witness.
    fn restore_resident(&mut self, s: &MtpInt8Snapshot, previous: Option<&MtpInt8Snapshot>) -> Result<()> {
        for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
            if page_shared(previous, p, page) {
                continue;
            }
            let state = self.physical()?.selected.as_ref().ok_or(Error::ContextPoisoned)?;
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                state.copy_from(i, p * n, &page.runs[i])?;
            }
        }
        self.current = Some(s.clone());
        Ok(())
    }
    /// Write the snapshot's host pages that the previous witness did not already hold.
    fn write_host_pages(&self, s: &MtpInt8Snapshot, previous: Option<&MtpInt8Snapshot>) -> Result<()> {
        let mut mapped = self.mapped_mut()?;
        for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
            if page_shared(previous, p, page) {
                continue;
            }
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                mapped.write(HOST_OFFSETS[i] + p * n, &page.runs[i])?;
            }
        }
        Ok(())
    }
    /// The modulo ring blocks as device copies from the mapped host pages, one run per contiguous slot range.
    fn restore_commands(&self, s: &MtpInt8Snapshot) -> Result<Vec<Command>> {
        let b1 = s.0.end.div_ceil(4);
        let b0 = b1.saturating_sub(self.slots);
        let mut commands = Vec::new();
        commands.try_reserve_exact(8).map_err(|_| Error::HostAllocation)?;
        let mut b = b0;
        while b < b1 {
            let slot = b % self.slots;
            let run = (b1 - b).min(self.slots - slot);
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                commands.push(Command::Copy {
                    dst: self.sub(i, slot * n, run * n)?,
                    src: self.mapped()?.address(HOST_OFFSETS[i] + b * n, run * n)?,
                    bytes: run * n,
                });
            }
            b += run;
        }
        Ok(commands)
    }
}
