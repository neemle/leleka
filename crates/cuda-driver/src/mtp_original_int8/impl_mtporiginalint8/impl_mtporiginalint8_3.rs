//! Moved out of the parent module by STRA-338: impl MtpOriginalInt8 (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MtpOriginalInt8<'ctx> {
    /// Restore real immutable host pages, then exact Original modulo ring blocks.
    /// The current witness is invalidated BEFORE any write; valid-end guards prevent
    /// O(1) future-backing pages from incorrectly skipping rematerialization.
    pub fn restore(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        s: &MtpInt8Snapshot,
    ) -> Result<()> {
        self.validate_snapshot(s)?;
        w.validate_context(self.context)?;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .current
            .as_ref()
            .is_some_and(|old| Rc::ptr_eq(&old.0, &s.0))
        {
            return Ok(());
        }
        let previous = self.current.take();
        if self.fully_resident()? {
            // Canonical snapshots remain genuine; restore overwritten accepted pages
            // to the same identity cells before publishing the restored witness.
            for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
                if previous.as_ref().is_some_and(|old| {
                    p < old.0.end.div_ceil(4)
                        && old.0.pages.get(p).is_some_and(|x| Rc::ptr_eq(x, page))
                }) {
                    continue;
                }
                let state = self
                    .physical()?
                    .selected
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?;
                for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                    state.copy_from(i, p * n, &page.runs[i])?;
                }
            }
            self.current = Some(s.clone());
            return Ok(());
        }
        let mut mapped = self.mapped_mut()?;
        for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
            if previous.as_ref().is_some_and(|old| {
                p < old.0.end.div_ceil(4) && old.0.pages.get(p).is_some_and(|x| Rc::ptr_eq(x, page))
            }) {
                continue;
            }
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                mapped.write(HOST_OFFSETS[i] + p * n, &page.runs[i])?;
            }
        }
        drop(mapped);
        let b1 = s.0.end.div_ceil(4);
        let b0 = b1.saturating_sub(self.slots);
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(8)
            .map_err(|_| Error::HostAllocation)?;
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
        if !commands.is_empty() {
            self.execute(w, commands)?;
        }
        self.current = Some(s.clone());
        Ok(())
    }
}
