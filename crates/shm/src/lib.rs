//! File mappings: a read-only view of a model file, and a read-write region that two processes map from the
//! same file to exchange activations (the NPU service protocol, `docs/npu-service.md`).
//!
//! The safe API of [`Shared`] copies bytes in and out (`write`, `read`) instead of lending references, because
//! another process may write the same memory at any time: protocol rounds decide who owns which range when,
//! and a copy is the only access that is sound regardless.

use std::io;
use std::path::Path;

/// A read-only view of a whole file. Model files are treated as immutable while mapped.
pub struct ReadMap {
    ptr: *const u8,
    len: usize,
    imp: imp::Handle,
}

// SAFETY: read-only, never mutated through this type; the pointer is valid for the value's lifetime.
unsafe impl Send for ReadMap {}
// SAFETY: see above; only shared reads exist.
unsafe impl Sync for ReadMap {}

impl ReadMap {
    pub fn open(path: &Path) -> io::Result<Self> {
        imp::open_read(path)
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `ptr` points to `len` readable bytes that live until drop.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ReadMap {
    fn drop(&mut self) {
        imp::close(self.ptr, self.len, &self.imp);
    }
}

/// A read-write region backed by a file, mapped by every process that opens the same path.
pub struct Shared {
    ptr: *mut u8,
    len: usize,
    imp: imp::Handle,
}

// SAFETY: access goes through byte copies (`write`/`read`); the pointer is valid for the value's lifetime.
// Concurrent access by other processes is the caller's protocol.
unsafe impl Send for Shared {}
// SAFETY: see above.
unsafe impl Sync for Shared {}

impl Shared {
    /// Create (or truncate) the file at `path` with `len` bytes and map it read-write.
    pub fn create(path: &Path, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::other("a shared region cannot be empty"));
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.set_len(len as u64)?;
        imp::map_shared(&file, len)
    }

    /// Map an existing region file created by [`Shared::create`].
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::other("region too large"))?;
        if len == 0 {
            return Err(io::Error::other("a shared region cannot be empty"));
        }
        imp::map_shared(&file, len)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    fn check(&self, offset: usize, bytes: usize) -> io::Result<()> {
        match offset.checked_add(bytes) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(io::Error::other(format!(
                "range {offset}+{bytes} is outside the {}-byte region",
                self.len
            ))),
        }
    }

    /// Copy `data` into the region at `offset`.
    pub fn write(&self, offset: usize, data: &[u8]) -> io::Result<()> {
        self.check(offset, data.len())?;
        // SAFETY: the range was checked against the mapping; `data` is a Rust slice the caller owns and the
        // mapping is separate memory, so the two cannot overlap.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset), data.len()) };
        Ok(())
    }

    /// Copy `out.len()` bytes at `offset` out of the region.
    pub fn read(&self, offset: usize, out: &mut [u8]) -> io::Result<()> {
        self.check(offset, out.len())?;
        // SAFETY: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(offset), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// The address of the byte at `offset`, for handing the memory to a library as a host buffer (the
    /// OpenVINO tensors of the NPU service). Using the pointer is the caller's `unsafe`.
    pub fn address_of(&self, offset: usize, bytes: usize) -> io::Result<*mut u8> {
        self.check(offset, bytes)?;
        // SAFETY: in range (checked), so the offset pointer stays inside the allocation.
        Ok(unsafe { self.ptr.add(offset) })
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        imp::close(self.ptr, self.len, &self.imp);
    }
}

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as imp;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix as imp;

#[cfg(test)]
mod tests;
