//! Moved out of the parent module by STRA-338: impl HostBuffer, impl CopyJob, impl ExpertFileMap, impl Drop_for_ExpertFileMap, impl CopyJob.

#[allow(unused_imports)]
use super::*;

impl HostBuffer {
    pub(crate) fn pinned(&self) -> bool {
        self.pinned
    }
    pub(crate) fn capacity(&self) -> usize {
        self.pageable.as_ref().map_or(self.bytes, Vec::capacity)
    }
    pub(crate) fn slot(&self, event: usize) -> WorkerSlot {
        WorkerSlot {
            address: self.address,
            bytes: self.bytes,
            event,
        }
    }
}
impl CopyJob {
    // Audit: the slices' lifetimes are erased into raw addresses here, and `copy_to` (a safe fn) dereferences
    // them later on a worker thread. Crate-private; sound only because every caller (`Source::job`/`raw_at`)
    // borrows them from owners the stager retains until its workers are joined.
    pub(crate) fn from_slices(parts: [&[u8]; 3], slot_capacity: usize) -> Result<Self> {
        let mut bytes = 0usize;
        let mut source = [(0, 0); 3];
        for (i, part) in parts.into_iter().enumerate() {
            if part.is_empty() {
                return Err(Error::InvalidSize);
            }
            bytes = bytes.checked_add(part.len()).ok_or(Error::InvalidSize)?;
            source[i] = (part.as_ptr() as usize, part.len());
        }
        if bytes > slot_capacity {
            return Err(Error::InvalidSize);
        }
        Ok(Self { source, bytes })
    }
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
    pub(crate) fn copy_to(&self, slot: WorkerSlot) -> Result<()> {
        if self.bytes > slot.bytes || slot.address == 0 {
            return Err(Error::InvalidSize);
        }
        let mut offset = 0usize;
        for (source, bytes) in self.source {
            let destination = slot.address.checked_add(offset).ok_or(Error::InvalidSize)?;
            let source_end = source.checked_add(bytes).ok_or(Error::InvalidSize)?;
            let destination_end = destination.checked_add(bytes).ok_or(Error::InvalidSize)?;
            if source == 0 || (source < destination_end && destination < source_end) {
                return Err(Error::InvalidSize);
            }
            // SAFETY: private construction used initialized immutable retained bank
            // slices; actor holds them until active==0. The claimed ring slot cannot
            // be overwritten until its recorded DMA event completes, and every active
            // claim is generation-fenced. Buffers outlive all joined workers.
            // Audit: after `Shared::stop` (abort/drain) the `issued` wait is released, so a late
            // worker may write a slot whose earlier job is still being copied by another worker or
            // whose DMA was never issued; that batch is being abandoned (never read), and the slot
            // buffers are freed only after every worker joined, so this stays confined to dead bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(source as *const u8, destination as *mut u8, bytes);
            }
            offset = offset.checked_add(bytes).ok_or(Error::InvalidSize)?;
        }
        Ok(())
    }
}
impl ExpertFileMap {
    pub(crate) fn open(
        owner: &leleka_model_format::qwen4exp::FileExpertSourceLease,
    ) -> Result<Self> {
        #[cfg(unix)]
        use std::os::fd::AsRawFd;
        owner.validate_current().map_err(|_| Error::InvalidSize)?;
        let bytes = usize::try_from(owner.indexed_bytes()).map_err(|_| Error::InvalidSize)?;
        if bytes == 0 {
            return Err(Error::InvalidSize);
        }
        // SAFETY: actual admitted regular-file FD/extent, retained by Source through
        // all workers and DMA. Published stable-source contract forbids in-place writes.
        // Audit RISK: a file truncated after the `validate_current` checks faults (SIGBUS) on the
        // missing pages; this is the same contract as `VerifiedGgufFile`, not detectable here.
        #[cfg(unix)]
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ,
                libc::MAP_SHARED,
                owner.file().as_raw_fd(),
                0,
            )
        };
        #[cfg(unix)]
        if ptr == libc::MAP_FAILED {
            return Err(Error::HostAllocation);
        }
        // Windows: a read-only view of the whole file (CreateFileMapping + MapViewOfFile); the same contract as the Linux mmap above.
        #[cfg(windows)]
        let ptr = {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: the admitted regular-file handle, retained by Source through all workers and DMA.
            unsafe { libc::map_file_readonly(owner.file().as_raw_handle().cast(), 0, bytes) }
        };
        #[cfg(windows)]
        if ptr.is_null() {
            return Err(Error::HostAllocation);
        }
        #[cfg(unix)]
        if ptr.is_null() {
            // SAFETY: `ptr` is the mapping (at address 0) that `mmap` just returned, `bytes` the length mapped; nothing references it yet.
            unsafe {
                libc::munmap(ptr, bytes);
            }
            return Err(Error::InvalidSize);
        }
        let map = Self {
            address: ptr as usize,
            bytes,
        };
        owner.validate_current().map_err(|_| Error::InvalidSize)?;
        Ok(map)
    }
    pub(crate) fn part(&self, absolute: u64, bytes: usize) -> Result<&[u8]> {
        let first = usize::try_from(absolute).map_err(|_| Error::InvalidSize)?;
        if first.checked_add(bytes).is_none_or(|n| n > self.bytes) {
            return Err(Error::InvalidSize);
        }
        // SAFETY: range checked inside live readonly mmap whose actual file is retained.
        Ok(unsafe { std::slice::from_raw_parts((self.address + first) as *const u8, bytes) })
    }
}
impl Drop for ExpertFileMap {
    fn drop(&mut self) {
        // SAFETY: exact base/length `mmap` returned. Every `&[u8]` from `part` borrows `&self`; the raw addresses copied into worker `CopyJob`s
        // are only dereferenced until the stager has joined its workers (`close_inner`), which happens before the `Source` holding this map drops.
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.address as *mut c_void, self.bytes);
        }
        #[cfg(windows)]
        unsafe {
            libc::unmap_file(self.address as *mut c_void);
        }
    }
}
impl CopyJob {
    pub(crate) fn owned_blob(&self) -> Result<Box<[u8]>> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.bytes)
            .map_err(|_| Error::HostAllocation)?;
        if data.capacity() > self.bytes {
            return Err(Error::BudgetExceeded);
        }
        data.resize(self.bytes, 0);
        self.copy_to(WorkerSlot {
            address: data.as_mut_ptr() as usize,
            bytes: data.len(),
            event: 0,
        })?;
        Ok(data.into_boxed_slice())
    }
}
