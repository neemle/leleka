//! Backing storage of a resident tensor (owned heap, mapped file span, huge pages): the unique source-id counter,
//! ResidentTensor accessors, and FileSpan, the read-only file mapping that unmaps itself on drop.

use super::{FileSpan, NEXT_SOURCE_ID, Ordering, ResidentStorage, ResidentTensor, Result};

pub(super) fn next_source_id() -> Result<u64> {
    let mut current = NEXT_SOURCE_ID.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1).ok_or("resident source identity exhausted")?;
        match NEXT_SOURCE_ID.compare_exchange(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(current),
            Err(actual) => current = actual,
        }
    }
}
impl ResidentTensor {
    pub(crate) fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
    /// The index entry these bytes were read from: the only proof a caller has that a tensor is the one it asked
    /// for, since the run returns them in the order it read them.
    pub(crate) fn tensor_number(&self) -> usize {
        self.tensor_number
    }
    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }
    /// True when the bytes are the verified file's own pages (the Original's `--mmap-experts` GGUF-in-place
    /// source), false for an owned RAM copy.
    pub(crate) fn file_mapped(&self) -> bool {
        matches!(self.bytes, ResidentStorage::Mapped(_))
    }
    pub(crate) fn backing(&self) -> crate::weight_source::BackingKind {
        self.bytes.backing()
    }
}
impl ResidentStorage {
    pub(super) fn backing(&self) -> crate::weight_source::BackingKind {
        use crate::weight_source::BackingKind;
        match self {
            Self::Owned(_) => BackingKind::Memory,
            Self::Mapped(_) => BackingKind::MappedFile,
            #[cfg(target_os = "linux")]
            Self::Huge(_) => BackingKind::HugePages,
        }
    }
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Mapped(span) => span.as_slice(),
            #[cfg(target_os = "linux")]
            Self::Huge(buffer) => buffer.as_slice(),
        }
    }
    /// The writable view of an owned copy. A read-only file mapping is never writable and is never a destination,
    /// so it hands back no bytes at all: a write aimed at one finds no room and is refused.
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Mapped(_) => &mut [],
            #[cfg(target_os = "linux")]
            Self::Huge(buffer) => buffer.as_mut_slice(),
        }
    }
    pub(super) fn len(&self) -> usize {
        self.as_slice().len()
    }
}
impl std::ops::Deref for ResidentStorage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}
impl FileSpan {
    #[allow(unsafe_code)]
    pub(super) fn as_slice(&self) -> &[u8] {
        // SAFETY: `base..base+map_len` is a live read-only mapping owned by `self`; `start + len <= map_len`
        // was checked at construction. The source file's stability is the `VerifiedGgufFile` contract (its
        // contents must not change while the handle and anything retained from it are alive).
        unsafe { std::slice::from_raw_parts(self.base.cast::<u8>().add(self.start), self.len) }
    }
}
impl Drop for FileSpan {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        // SAFETY: exact base/length returned by mmap; no borrow of the slice outlives `self`.
        unsafe {
            let _ = rustix::mm::munmap(self.base, self.map_len);
        }
        #[cfg(windows)]
        // SAFETY: exact view base returned by `map_file_readonly`; no borrow of the slice outlives `self`.
        unsafe {
            let _ = leleka_libc_shim::unmap_file(self.base);
        }
    }
}
