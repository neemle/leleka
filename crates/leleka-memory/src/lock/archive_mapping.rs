//! A read-only mapping of the sealed archive descriptor and the bookkeeping of what is locked in it.
//!
//! This module holds no system call: the `mmap`, `mlock`, `mincore`, `madvise` and `munmap` calls are made by the
//! [`PageLocking`] adapter handed in at map time (`leleka-memory-os` in production), so the governor stays free of
//! `libc`. An address is a plain integer here: nothing in this crate dereferences it.

use super::{LockOutcome, PAGE, SharedPageLocking};
use std::io;
use std::os::fd::BorrowedFd;

/// A read-only `MAP_SHARED` mapping of a descriptor, held only for `mlock`, `mincore` and `madvise`.
///
/// Invariants (the whole safety argument of this module):
/// * `addr..addr+len` is a live mapping created by `pages.map_readonly` and unmapped exactly once, in `Drop`;
/// * the address is only handed back to `pages`, never turned into a reference or slice, so there is nothing to
///   dangle, alias or fault on (and the sealed memfd cannot shrink under it);
/// * every range handed to `pages` is checked `offset + n <= len` and page aligned first.
pub struct FdMapping {
    pages: SharedPageLocking,
    addr: usize,
    len: usize,
    locked: u64,
    /// Ranges locked by `lock_ranges` (a sparse archive locks its extents only; the prefix counter above stays 0).
    locked_spans: Vec<(u64, u64)>,
}

impl FdMapping {
    /// Map `len` bytes of `fd` read-only. `len` must be non-zero and the descriptor at least that long.
    pub fn map_readonly(pages: SharedPageLocking, fd: BorrowedFd<'_>, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty mapping"));
        }
        let addr = pages.map_readonly(fd, len)?;
        Ok(Self { pages, addr, len, locked: 0, locked_spans: Vec::new() })
    }
    /// Raise the soft `RLIMIT_MEMLOCK` to `to` (never above the hard limit).
    pub fn raise_memlock_soft(&self, to: u64) -> io::Result<()> {
        self.pages.raise_memlock_soft(to)
    }
    pub fn start(&self) -> u64 {
        self.addr as u64
    }
    pub fn len(&self) -> u64 {
        self.len as u64
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn locked_bytes(&self) -> u64 {
        self.locked
    }
    fn range(&self, offset: u64, n: u64) -> io::Result<(usize, usize)> {
        if !offset.is_multiple_of(PAGE)
            || n == 0
            || offset.checked_add(n).is_none_or(|end| end > self.len as u64)
            || usize::try_from(offset).is_err()
            || usize::try_from(n).is_err()
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "range outside the mapping"));
        }
        // `offset <= len` was checked, so the result stays inside (or one past) the mapping.
        Ok((self.addr + offset as usize, n as usize))
    }
    /// Lock `chunk` bytes at a time, calling `allow(bytes_that_may_fault_in)` before each; stop at the first refusal.
    /// A chunk that is swapped out must be read back from swap (host memory), which is why the guard exists.
    pub fn lock(&mut self, chunk: u64, mut allow: impl FnMut(u64) -> bool) -> LockOutcome {
        let chunk = chunk.max(PAGE) / PAGE * PAGE;
        let total = self.len as u64;
        let mut offset = self.locked;
        while offset < total {
            let n = chunk.min(total - offset);
            if !allow(n) {
                return LockOutcome::Partial {
                    locked: self.locked,
                    wanted: total,
                    why: "host memory guard refused the next chunk".into(),
                };
            }
            let (ptr, n_usize) = match self.range(offset, n) {
                Ok(r) => r,
                Err(e) => return LockOutcome::Partial { locked: self.locked, wanted: total, why: e.to_string() },
            };
            if let Err(e) = self.pages.lock(ptr, n_usize) {
                return LockOutcome::Partial { locked: self.locked, wanted: total, why: format!("mlock: {e}") };
            }
            offset += n;
            self.locked = offset;
        }
        LockOutcome::Locked { bytes: self.locked }
    }
    /// `mlock` the `n` bytes at `offset` of the mapping; the reason when that fails.
    fn mlock_range(&self, offset: u64, n: u64) -> Result<(), String> {
        let (ptr, n_usize) = self.range(offset, n).map_err(|e| e.to_string())?;
        self.pages.lock(ptr, n_usize).map_err(|e| format!("mlock: {e}"))
    }
    /// Ask `allow`, then `mlock` and record the `n` bytes at `offset`; the reason when either refuses.
    fn lock_chunk(&mut self, offset: u64, n: u64, allow: &mut impl FnMut(u64) -> bool) -> Result<(), String> {
        if !allow(n) {
            return Err("host memory guard refused the next chunk".to_owned());
        }
        self.mlock_range(offset, n)?;
        self.locked_spans.push((offset, n));
        Ok(())
    }
    /// Lock only `spans` (the extents a sparse archive holds), `chunk` bytes at a time, calling
    /// `allow(bytes_that_may_fault_in)` before each; stop at the first refusal. The holes between the spans are never
    /// touched: `mlock` of a hole in a shmem file allocates zero pages for it (the sparse copy would silently become
    /// the full 55 GB again), so a range outside the spans is not representable here. `check_spans` runs first. The
    /// counter `locked_bytes` is the sum of the locked spans.
    pub fn lock_ranges(
        &mut self,
        spans: &[super::Span],
        chunk: u64,
        mut allow: impl FnMut(u64) -> bool,
    ) -> LockOutcome {
        let wanted = super::spans_bytes(spans);
        if let Err(why) = super::check_spans(spans, self.len as u64) {
            return LockOutcome::Partial { locked: 0, wanted, why };
        }
        let chunk = chunk.max(PAGE) / PAGE * PAGE;
        let mut locked = 0u64;
        for &(span_offset, span_len) in spans {
            let mut done = 0u64;
            while done < span_len {
                let n = chunk.min(span_len - done);
                if let Err(why) = self.lock_chunk(span_offset + done, n, &mut allow) {
                    return LockOutcome::Partial { locked, wanted, why };
                }
                done += n;
                locked += n;
                self.locked = locked;
            }
        }
        LockOutcome::Locked { bytes: locked }
    }
    /// Unlock everything this mapping locked.
    pub fn unlock(&mut self) {
        if self.locked > 0 && self.locked_spans.is_empty() {
            self.pages.unlock(self.addr, self.locked as usize);
        }
        for (offset, n) in std::mem::take(&mut self.locked_spans) {
            if let Ok((ptr, n_usize)) = self.range(offset, n) {
                self.pages.unlock(ptr, n_usize);
            }
        }
        self.locked = 0;
    }
    /// Which 4 KiB pages of `offset..offset+n` are in memory (`mincore`), one flag per page. For a descriptor the
    /// caller may not write, newer kernels report every page resident: use the smaps number for totals.
    pub fn incore(&self, offset: u64, n: u64) -> io::Result<Vec<bool>> {
        let (ptr, n_usize) = self.range(offset, n)?;
        let pages = n_usize.div_ceil(PAGE as usize);
        let mut vec = vec![0u8; pages];
        self.pages.resident_pages(ptr, n_usize, &mut vec)?;
        Ok(vec.into_iter().map(|b| b & 1 == 1).collect())
    }
    /// Bring `offset..offset+n` into memory (read faults, including from swap) without touching the bytes.
    pub fn populate(&self, offset: u64, n: u64) -> io::Result<()> {
        let (ptr, n_usize) = self.range(offset, n)?;
        self.pages.populate(ptr, n_usize)
    }
}

impl Drop for FdMapping {
    fn drop(&mut self) {
        // `addr`/`len` are exactly what `map_readonly` returned/was given, and `drop` runs once; munlock is implied.
        self.pages.unmap(self.addr, self.len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lock::PageLocking;
    use std::os::fd::AsFd;
    use std::sync::{Arc, Mutex};

    /// Records every call and answers with a fake address, so the bookkeeping runs without any system call.
    #[derive(Default)]
    struct RecordingPages {
        calls: Mutex<Vec<String>>,
    }

    impl RecordingPages {
        fn note(&self, call: String) {
            self.calls.lock().unwrap().push(call);
        }
    }

    impl PageLocking for RecordingPages {
        fn map_readonly(&self, _fd: BorrowedFd<'_>, len: usize) -> io::Result<usize> {
            self.note(format!("map {len}"));
            Ok(0x10_0000)
        }
        fn unmap(&self, address: usize, len: usize) {
            self.note(format!("unmap {address:#x} {len}"));
        }
        fn lock(&self, address: usize, len: usize) -> io::Result<()> {
            self.note(format!("lock {address:#x} {len}"));
            Ok(())
        }
        fn unlock(&self, address: usize, len: usize) {
            self.note(format!("unlock {address:#x} {len}"));
        }
        fn resident_pages(&self, _address: usize, _len: usize, page_flags: &mut [u8]) -> io::Result<()> {
            page_flags.fill(1);
            Ok(())
        }
        fn populate(&self, _address: usize, _len: usize) -> io::Result<()> {
            Ok(())
        }
        fn raise_memlock_soft(&self, _to: u64) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn locking_and_unmapping_go_through_the_port_with_checked_addresses() {
        let pages = Arc::new(RecordingPages::default());
        let file = std::fs::File::open("/dev/null").unwrap();
        let mut mapping = FdMapping::map_readonly(pages.clone(), file.as_fd(), 4 * PAGE as usize).unwrap();
        let outcome = mapping.lock(2 * PAGE, |_| true);
        assert_eq!(outcome, LockOutcome::Locked { bytes: 4 * PAGE });
        assert_eq!(mapping.incore(PAGE, 2 * PAGE).unwrap(), [true, true]);
        assert!(mapping.populate(3 * PAGE, 2 * PAGE).is_err(), "outside the mapping: refused before the port");
        mapping.unlock();
        drop(mapping);
        let calls = pages.calls.lock().unwrap().clone();
        assert_eq!(
            calls,
            ["map 16384", "lock 0x100000 8192", "lock 0x102000 8192", "unlock 0x100000 16384", "unmap 0x100000 16384"]
        );
    }
}
