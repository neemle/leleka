//! DeviceBuffer host/device copies (whole buffer and ranges, staged through a host Vec, synchronised) and its release
//! and Drop, plus the LELEKA_CHAIN 'mtp' selector chain_selects_mtp with its no-driver stubs.

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use super::original_verify;
use super::{DeviceBuffer, Error, Result, combine, compute_drain, vram_ledger};

impl DeviceBuffer<'_> {
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub(super) fn staging(&self, actual: usize) -> Result<Vec<u8>> {
        if actual != self.bytes {
            return Err(Error::ShapeMismatch { expected: self.bytes, actual });
        }
        if self.context.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        let mut staging = Vec::new();
        staging.try_reserve_exact(self.bytes).map_err(|_| Error::HostAllocation)?;
        staging.resize(self.bytes, 0);
        Ok(staging)
    }
    pub fn copy_from(&mut self, input: &[u8]) -> Result<()> {
        self.copy_from_shared(input)
    }
    /// `copy_from` through a shared borrow, for a buffer behind a `DeviceRef` (the PLE history image the held
    /// verify graphs read in place): the same staging, copy and synchronisation, so the caller keeps the device idle
    /// of other writers to the buffer.
    pub fn copy_from_shared(&self, input: &[u8]) -> Result<()> {
        let mut staging = self.staging(input.len())?;
        staging.copy_from_slice(input);
        self.copy_staged(staging, false).map(|_| ())
    }
    /// Consume genuine whole-buffer host staging without an intermediate clone.
    /// Byte ownership is not a source, finite or device-completion certificate.
    pub fn copy_from_owned(&mut self, input: Vec<u8>) -> Result<()> {
        // Preserve the original staging() shape-before-poison admission order.
        if input.len() != self.bytes {
            return Err(Error::ShapeMismatch { expected: self.bytes, actual: input.len() });
        }
        if self.context.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        // Exactly the existing attempted-copy/synchronize/restore and retained
        // staging rule. No source storage is released while work is uncertain.
        self.copy_staged(input, false).map(|_| ())
    }
    /// Copy a nonempty checked subspan. Owned staging remains alive through
    /// synchronization, with the same poisoning/leak rule as whole-buffer copies.
    pub fn copy_from_range(&mut self, offset: usize, input: &[u8]) -> Result<()> {
        self.copy_from_range_shared(offset, input)
    }
    /// The same transfer through a shared borrow, for arenas their single
    /// owner thread shares between read-only views (`Rc<DeviceBuffer>`).
    /// Ranges are checked and the copy is synchronised exactly like
    /// `copy_from_range`; callers keep writes to disjoint spans.
    pub(crate) fn copy_from_range_shared(&self, offset: usize, input: &[u8]) -> Result<()> {
        if self.context.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        let handle = self.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(self.bytes, offset, input.len())?;
        let mut staging = Vec::new();
        staging.try_reserve_exact(input.len()).map_err(|_| Error::HostAllocation)?;
        staging.extend_from_slice(input);
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_from(handle, &staging);
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget(staging);
            return combine(combine(copy, sync), guard.finish());
        }
        combine(copy, guard.finish())
    }
    /// Read back a nonempty checked subspan. Owned staging stays alive through
    /// synchronization with the same poisoning/leak rule as whole-buffer reads;
    /// a failed synchronization never returns its bytes.
    pub fn copy_to_range(&self, offset: usize, output: &mut [u8]) -> Result<()> {
        let staging = self.copy_range_staged(offset, output.len())?;
        output.copy_from_slice(&staging);
        Ok(())
    }
    /// `copy_to_range` that hands the completed staging over instead of copying it into a second buffer: the same
    /// transfer, synchronization and poisoning/leak rule, the same bytes, one allocation and one copy fewer.
    pub fn copy_to_range_owned(&self, offset: usize, bytes: usize) -> Result<Vec<u8>> {
        self.copy_range_staged(offset, bytes)
    }
    fn copy_range_staged(&self, offset: usize, bytes: usize) -> Result<Vec<u8>> {
        if self.context.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        let handle = self.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(self.bytes, offset, bytes)?;
        let mut staging = Vec::new();
        staging.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
        staging.resize(bytes, 0);
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(handle, &mut staging);
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget(staging);
            return combine(combine(copy, sync), guard.finish()).map(|()| Vec::new());
        }
        combine(copy, guard.finish())?;
        Ok(staging)
    }
    pub fn copy_to(&self, output: &mut [u8]) -> Result<()> {
        let staging = self.staging(output.len())?;
        let staging = self.copy_staged(staging, true)?;
        output.copy_from_slice(&staging);
        Ok(())
    }
    /// Return the completed whole-buffer readback without a second host copy.
    /// The staging remains owned through the same synchronization and poison
    /// handling as `copy_to`; a failed synchronization never returns its bytes.
    pub fn copy_to_owned(&self, expected_bytes: usize) -> Result<Vec<u8>> {
        let staging = self.staging(expected_bytes)?;
        self.copy_staged(staging, true)
    }
    pub(super) fn copy_staged(&self, mut staging: Vec<u8>, to_host: bool) -> Result<Vec<u8>> {
        let handle = self.handle.ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let copy = if to_host {
            self.context.driver.api.copy_to(handle, &mut staging)
        } else {
            self.context.driver.api.copy_from(handle, &staging)
        };
        // Even copy errors can report earlier asynchronous work. Synchronize
        // on every attempted copy before considering the staging reclaimable.
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.context.poisoned.set(true);
            // CUDA may still reference these owned host bytes. A poisoned
            // context admits no further copy, limiting this leak to one buffer
            // (at most its context budget), regardless of caller lifetimes.
            std::mem::forget(staging);
            return combine(combine(copy, sync), guard.finish()).map(|()| Vec::new());
        }
        combine(copy, guard.finish())?;
        Ok(staging)
    }
    pub fn release(mut self) -> Result<()> {
        self.free()
    }
    pub(super) fn free(&mut self) -> Result<()> {
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        if self.borrowed {
            return Ok(());
        }
        vram_ledger::note_free(&self.context.retained.vram_ledger, handle.qwen_address());
        if compute_drain::background() != 0 && !self.context.poisoned.get() {
            // a chunk expert stream is in flight: do not synchronize the device now
            return self.context.defer_free(handle, self.bytes);
        }
        let guard = self.context.enter()?;
        let free = self.context.driver.api.free(handle);
        if free.is_ok() {
            self.context.allocated.set(self.context.allocated.get() - self.bytes);
        }
        combine(free, guard.finish())
    }
}
impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        let _ = self.free();
    }
}

/// `LELEKA_CHAIN` selects the chain-kernel group `mtp` (claude/chain-kernels): the draft step reads the
/// hyper-connections with the staged variant the Original runs on this card (bit-identical to the plain one) and uses
/// the load-hoisted attention kernels.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub fn chain_selects_mtp() -> bool {
    original_verify::chain::flags().mtp
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub fn chain_selects_mtp() -> bool {
    false
}
/// Without the CUDA driver there is no chain window: the override is a no-op.
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub fn set_chain_down_override(_: i8) {}
