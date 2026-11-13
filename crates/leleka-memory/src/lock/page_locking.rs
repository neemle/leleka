//! The port the archive guard locks and inspects pages through (STRA-338).
//!
//! The governor decides what to lock and when; the system calls (`mmap`, `mlock`, `mincore`, `madvise`, `munmap`,
//! `setrlimit`) belong to an adapter in an L3 crate (`leleka-memory-os`), so this crate stays free of `libc`. Addresses
//! are plain integers handed back to the adapter that produced them and are never dereferenced here.

use std::io;
use std::os::fd::BorrowedFd;
use std::sync::Arc;

/// A page-locking adapter shared by the governor and the mappings it creates.
pub type SharedPageLocking = Arc<dyn PageLocking>;

/// Page-level operations on a read-only mapping of the sealed archive descriptor.
pub trait PageLocking: Send + Sync {
    /// Map `len` bytes of `fd` read-only and shared; the address of the mapping.
    fn map_readonly(&self, fd: BorrowedFd<'_>, len: usize) -> io::Result<usize>;
    /// Unmap a mapping returned by [`Self::map_readonly`] (this also drops its locks).
    fn unmap(&self, address: usize, len: usize);
    /// Lock `len` bytes at `address` in RAM (`mlock`).
    fn lock(&self, address: usize, len: usize) -> io::Result<()>;
    /// Release the lock of `len` bytes at `address` (`munlock`); a failure is ignored by the caller.
    fn unlock(&self, address: usize, len: usize);
    /// One byte per page of `address..address+len`: the lowest bit is set when the page is in memory (`mincore`).
    fn resident_pages(&self, address: usize, len: usize, page_flags: &mut [u8]) -> io::Result<()>;
    /// Bring `address..address+len` into memory without touching the bytes (`MADV_POPULATE_READ`).
    fn populate(&self, address: usize, len: usize) -> io::Result<()>;
    /// Raise the soft `RLIMIT_MEMLOCK` to `to`, never above the hard limit.
    fn raise_memlock_soft(&self, to: u64) -> io::Result<()>;
}
