//! The Linux page-locking adapter: the system calls behind `leleka_memory::lock::PageLocking`.
//!
//! Every call takes an address and a length that `leleka_memory::lock::FdMapping` already checked against its live
//! mapping (page aligned, inside the length). No address is ever dereferenced here: they only travel to `mlock`,
//! `mincore`, `madvise` and `munmap`, so there is nothing to dangle, alias or fault on.

use leleka_memory::lock::PageLocking;
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd};

/// `mmap`, `mlock`, `mincore`, `madvise` and `setrlimit` over a read-only shared mapping of a descriptor.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinuxPageLocking;

fn check(result: libc::c_int) -> io::Result<()> {
    if result == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

impl PageLocking for LinuxPageLocking {
    fn map_readonly(&self, fd: BorrowedFd<'_>, len: usize) -> io::Result<usize> {
        // SAFETY: a fresh anonymous-address mapping request (null hint, no MAP_FIXED): it cannot replace any existing
        // mapping; `fd` is a live descriptor for the duration of the call; the result is checked against MAP_FAILED.
        let addr =
            unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd.as_raw_fd(), 0) };
        if addr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(addr as usize)
    }

    fn unmap(&self, address: usize, len: usize) {
        // SAFETY: the caller passes exactly what `map_readonly` returned and was given, once; nothing borrows the
        // mapping. munlock is implied by munmap.
        unsafe {
            libc::munmap(address as *mut libc::c_void, len);
        }
    }

    fn lock(&self, address: usize, len: usize) -> io::Result<()> {
        // SAFETY: `address..address+len` lies inside a live mapping of the caller; mlock only faults and pins pages.
        check(unsafe { libc::mlock(address as *const libc::c_void, len) })
    }

    fn unlock(&self, address: usize, len: usize) {
        // SAFETY: `address..address+len` lies inside a live mapping of the caller; munlock only unpins pages.
        let _ = unsafe { libc::munlock(address as *const libc::c_void, len) };
    }

    fn resident_pages(&self, address: usize, len: usize, page_flags: &mut [u8]) -> io::Result<()> {
        // SAFETY: `address..address+len` lies inside a live mapping of the caller; `page_flags` has one byte per page
        // of the range (the caller sizes it).
        check(unsafe { libc::mincore(address as *mut libc::c_void, len, page_flags.as_mut_ptr()) })
    }

    fn populate(&self, address: usize, len: usize) -> io::Result<()> {
        // SAFETY: `address..address+len` lies inside a live mapping of the caller; MADV_POPULATE_READ changes no
        // contents.
        check(unsafe { libc::madvise(address as *mut libc::c_void, len, libc::MADV_POPULATE_READ) })
    }

    fn raise_memlock_soft(&self, to: u64) -> io::Result<()> {
        let mut lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: `lim` is a valid, writable rlimit for the duration of the call.
        check(unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut lim) })?;
        lim.rlim_cur = to.min(lim.rlim_max);
        // SAFETY: `lim` is a valid, initialized rlimit.
        check(unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &lim) })
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use leleka_memory::lock::{FdMapping, LockOutcome};
    use std::sync::Arc;

    const PAGE: u64 = 4096;

    fn map_readonly(fd: BorrowedFd<'_>, len: usize) -> io::Result<FdMapping> {
        FdMapping::map_readonly(Arc::new(LinuxPageLocking), fd, len)
    }
    use std::io::Write;
    use std::os::fd::AsFd;

    fn file(len: usize) -> std::fs::File {
        let mut f = tempfile_in_target();
        f.write_all(&vec![7u8; len]).unwrap();
        f.flush().unwrap();
        f
    }
    fn tempfile_in_target() -> std::fs::File {
        // an unlinked file under the system temp dir
        let path = std::env::temp_dir().join(format!(
            "leleka-memory-lock-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        f
    }

    #[test]
    fn maps_locks_inside_the_limit_and_reports_incore() {
        let f = file(64 * 4096);
        let mut m = map_readonly(f.as_fd(), 64 * 4096).unwrap();
        assert_eq!(m.len(), 64 * 4096);
        let mut asked = Vec::new();
        let outcome = m.lock(16 * 4096, |n| {
            asked.push(n);
            true
        });
        // 64 pages = 256 KiB: inside any RLIMIT_MEMLOCK of 8 MiB
        assert_eq!(outcome, LockOutcome::Locked { bytes: 64 * 4096 }, "{outcome:?}");
        assert_eq!(asked, vec![16 * 4096; 4]);
        let pages = m.incore(0, 64 * 4096).unwrap();
        assert_eq!(pages.len(), 64);
        assert!(pages.iter().all(|&p| p));
        m.populate(0, 64 * 4096).unwrap();
        m.unlock();
        assert_eq!(m.locked_bytes(), 0);
    }

    #[test]
    fn the_guard_stops_the_lock_between_chunks() {
        let f = file(32 * 4096);
        let mut m = map_readonly(f.as_fd(), 32 * 4096).unwrap();
        let mut calls = 0;
        let outcome = m.lock(8 * 4096, |_| {
            calls += 1;
            calls <= 2
        });
        assert!(matches!(outcome, LockOutcome::Partial { locked, .. } if locked == 16 * 4096), "{outcome:?}");
        assert_eq!(m.locked_bytes(), 16 * 4096);
    }

    #[test]
    fn ranges_outside_the_mapping_or_unaligned_are_refused_before_any_syscall() {
        let f = file(8 * 4096);
        let m = map_readonly(f.as_fd(), 8 * 4096).unwrap();
        assert!(m.incore(4096, 8 * 4096).is_err());
        assert!(m.incore(1, 4096).is_err());
        assert!(m.populate(0, 0).is_err());
        assert!(m.populate(u64::MAX - 100, 4096).is_err());
        assert!(m.incore(0, 8 * 4096).is_ok());
    }

    #[test]
    fn an_empty_mapping_is_refused() {
        let f = file(4096);
        assert!(map_readonly(f.as_fd(), 0).is_err());
    }

    /// An anonymous memfd of `pages` pages with data in the page ranges `data` (everything else is a hole).
    fn sparse_memfd(pages: u64, data: &[(u64, u64)]) -> std::fs::File {
        use std::os::fd::FromRawFd;
        use std::os::unix::fs::FileExt;
        // SAFETY: memfd_create returns a fresh descriptor that nothing else owns; File takes ownership of it.
        let f = unsafe {
            let fd = libc::memfd_create(c"leleka-lock-test".as_ptr(), 0);
            assert!(fd >= 0, "memfd_create: {}", io::Error::last_os_error());
            std::fs::File::from_raw_fd(fd)
        };
        f.set_len(pages * PAGE).unwrap();
        for &(first, count) in data {
            for page in first..first + count {
                f.write_all_at(&vec![0xA5u8; PAGE as usize], page * PAGE).unwrap();
            }
        }
        f
    }
    fn allocated(f: &std::fs::File) -> u64 {
        use std::os::unix::fs::MetadataExt;
        f.metadata().unwrap().blocks() * 512
    }
    fn pages_to_spans(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        ranges.iter().map(|&(first, count)| (first * PAGE, count * PAGE)).collect()
    }

    #[test]
    fn locking_and_populating_the_extents_of_a_sparse_memfd_allocates_nothing_in_the_holes() {
        let data = [(10u64, 4u64), (100, 6)];
        let spans = pages_to_spans(&data);
        let f = sparse_memfd(256, &data);
        assert_eq!(allocated(&f), 10 * PAGE, "only the pages written exist");
        let mut m = map_readonly(f.as_fd(), (256 * PAGE) as usize).unwrap();
        assert_eq!(allocated(&f), 10 * PAGE, "mapping a sparse file allocates nothing");
        let outcome = m.lock_ranges(&spans, 4 * PAGE, |_| true);
        assert_eq!(outcome, LockOutcome::Locked { bytes: 10 * PAGE }, "{outcome:?}");
        assert_eq!(m.locked_bytes(), 10 * PAGE);
        assert_eq!(allocated(&f), 10 * PAGE, "locking the extents instantiated no hole");
        for &(offset, n) in &spans {
            m.populate(offset, n).unwrap();
        }
        assert_eq!(allocated(&f), 10 * PAGE, "populating the extents instantiated no hole");
        m.unlock();
        assert_eq!(m.locked_bytes(), 0);
        assert_eq!(allocated(&f), 10 * PAGE);
    }

    #[test]
    fn locking_the_whole_mapping_of_a_sparse_memfd_does_allocate_the_holes_which_is_why_ranges_exist() {
        // the negative control of the test above: if this stopped allocating, the extents-only lock would no longer be
        // needed
        let f = sparse_memfd(256, &[(10, 4), (100, 6)]);
        let mut m = map_readonly(f.as_fd(), (256 * PAGE) as usize).unwrap();
        let outcome = m.lock(64 * PAGE, |_| true);
        assert_eq!(outcome, LockOutcome::Locked { bytes: 256 * PAGE }, "{outcome:?}");
        assert_eq!(allocated(&f), 256 * PAGE, "mlock of a shmem hole allocates a zero page");
    }

    #[test]
    fn lock_ranges_refuses_spans_that_are_unaligned_overlapping_unsorted_or_outside_before_any_syscall() {
        let f = sparse_memfd(16, &[(0, 2)]);
        let mut m = map_readonly(f.as_fd(), (16 * PAGE) as usize).unwrap();
        for bad in [
            vec![(1, PAGE)],
            vec![(0, 2 * PAGE), (PAGE, PAGE)],
            vec![(4 * PAGE, PAGE), (0, PAGE)],
            vec![(15 * PAGE, 2 * PAGE)],
            vec![(0, 0)],
        ] {
            let outcome = m.lock_ranges(&bad, PAGE, |_| panic!("the guard must not be consulted for an invalid span"));
            assert!(matches!(outcome, LockOutcome::Partial { locked: 0, .. }), "{bad:?}: {outcome:?}");
        }
        assert_eq!(m.locked_bytes(), 0);
        assert_eq!(allocated(&f), 2 * PAGE);
    }

    #[test]
    fn the_guard_can_stop_a_ranged_lock_between_chunks_and_unlock_releases_what_was_locked() {
        let f = sparse_memfd(64, &[(0, 8), (32, 8)]);
        let mut m = map_readonly(f.as_fd(), (64 * PAGE) as usize).unwrap();
        let spans = pages_to_spans(&[(0, 8), (32, 8)]);
        let mut calls = 0;
        let outcome = m.lock_ranges(&spans, 4 * PAGE, |_| {
            calls += 1;
            calls <= 3
        });
        let LockOutcome::Partial { locked, wanted, .. } = outcome else { panic!("{outcome:?}") };
        assert_eq!((locked, wanted), (12 * PAGE, 16 * PAGE), "{outcome:?}");
        assert_eq!(m.locked_bytes(), 12 * PAGE);
        m.unlock();
        assert_eq!(m.locked_bytes(), 0);
        assert_eq!(allocated(&f), 16 * PAGE);
    }
}
