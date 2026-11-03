//! Keeping the sealed KAR memfd resident.
//!
//! A sealed memfd is shmem: its 55 GB are charged to `Shmem`, are NOT counted by `MemAvailable`, and are swappable.
//! Page-cache pressure (the Original reading the same KAR file next to the memfd, a shard read, a `cat`) can push
//! them to swap, which turns every PLE row read into a major fault. Three layers defend against it:
//!
//! 1. **Lock** the pages: `mmap` the descriptor read-only and `mlock` it in chunks. Needs `RLIMIT_MEMLOCK` >= the
//!    archive or `CAP_IPC_LOCK`; the plan is decided from the limits first (`plan_lock`) so a host that cannot lock does not
//!    fault 55 GB in for nothing, and the refusal carries the fix (`LimitMEMLOCK=infinity`, `ulimit -l`, `setcap`).
//! 2. **Detect** swapped pages: the swap of the mapping from `/proc/self/smaps` (exact) and `mincore` (which pages).
//! 3. **Heal**: when pages are found swapped out and the host has the memory, `MADV_POPULATE_READ` brings them back,
//!    rate limited and guarded by the same floors as everything else.
//!
//! The mapping is never dereferenced: it exists only as an address range for `mlock`/`mincore`/`madvise`, so no
//! reference into it can dangle, race with the GPU or fault (a sealed memfd cannot shrink either).

use crate::procfs::{self, ProcStatus};
use serde::Serialize;

pub const CAP_IPC_LOCK_BIT: u64 = 1 << 14;
const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LockMode {
    /// Do not lock; still detect and report.
    Off,
    /// Lock when the limits allow it, otherwise report why and fall back to detect + heal (default).
    Try,
    /// Refuse to start without the lock.
    Require,
}

impl LockMode {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "off" | "0" => Some(Self::Off),
            "try" | "auto" => Some(Self::Try),
            "require" | "on" | "1" => Some(Self::Require),
            _ => None,
        }
    }
}

/// What to do about locking, decided from the numbers alone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum LockDecision {
    /// Lock now; `raise_soft_to` first lifts the soft limit to the hard one when that is what it takes.
    Attempt { raise_soft_to: Option<u64> },
    /// Locking is switched off.
    Off,
    /// The limits cannot cover the archive.
    Insufficient { need: u64, soft: u64, hard: u64, advice: Vec<String> },
}

/// Pure: can `len` bytes be locked given `RLIMIT_MEMLOCK` (`soft`, `hard`), what is already locked and the capabilities?
pub fn plan_lock(mode: LockMode, len: u64, memlock: Option<(u64, u64)>, status: &ProcStatus) -> LockDecision {
    if mode == LockMode::Off {
        return LockDecision::Off;
    }
    if status.cap_eff.is_some_and(|c| c & CAP_IPC_LOCK_BIT != 0) {
        return LockDecision::Attempt { raise_soft_to: None };
    }
    let already = status.vm_lck.unwrap_or(0);
    let need = len.saturating_add(already);
    match memlock {
        Some((soft, _)) if soft >= need => LockDecision::Attempt { raise_soft_to: None },
        Some((_, hard)) if hard >= need => LockDecision::Attempt { raise_soft_to: Some(need) },
        Some((soft, hard)) => LockDecision::Insufficient {
            need,
            soft,
            hard,
            advice: vec![
                format!("raise RLIMIT_MEMLOCK to at least {} MiB: systemd `LimitMEMLOCK=infinity` in the service unit (the leleka unit sets it), or `ulimit -l unlimited` / /etc/security/limits.conf `memlock` for the user", need >> 20),
                "or grant the binary CAP_IPC_LOCK (`setcap cap_ipc_lock+ep` / systemd `AmbientCapabilities=CAP_IPC_LOCK`)".into(),
                "without the lock the guard still detects swapped pages and pulls them back (MADV_POPULATE_READ); lower vm.swappiness and `MemoryLow=` on the service cgroup also keep the memfd out of swap".into(),
            ],
        },
        None => LockDecision::Attempt { raise_soft_to: None },
    }
}

/// How a lock attempt ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum LockOutcome {
    Locked { bytes: u64 },
    /// Some chunks locked before the kernel (or the guard) said stop.
    Partial { locked: u64, wanted: u64, why: String },
    NotAttempted { why: String },
}

impl LockOutcome {
    pub fn locked_bytes(&self) -> u64 {
        match self {
            LockOutcome::Locked { bytes } => *bytes,
            LockOutcome::Partial { locked, .. } => *locked,
            LockOutcome::NotAttempted { .. } => 0,
        }
    }
}

/// The swap state of the mapping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Residency {
    pub mapping_bytes: u64,
    /// `Swap:` of the mapping in `/proc/self/smaps` (shmem pages in swap).
    pub swapped_bytes: u64,
    /// `Rss:` of the mapping (pages in this process's page tables; grows when the lock/populate runs).
    pub rss_bytes: u64,
    /// `Locked:` of the mapping.
    pub locked_bytes: u64,
}

/// Find the mapping that starts at `start` in `smaps` text and report its swap.
pub fn residency_from_smaps(smaps: &str, start: u64, len: u64) -> Option<Residency> {
    procfs::parse_smaps(smaps)
        .into_iter()
        .find(|e| e.start == start && e.end - e.start >= len)
        .map(|e| Residency { mapping_bytes: e.end - e.start, swapped_bytes: e.swap, rss_bytes: e.rss, locked_bytes: e.locked })
}

/// A byte range `(offset, len)` of the archive mapping.
pub type Span = (u64, u64);

/// Total bytes of a list of spans.
pub fn spans_bytes(spans: &[Span]) -> u64 {
    spans.iter().map(|s| s.1).sum()
}

/// Are the spans usable for `mlock` / `madvise` on a mapping of `len` bytes: page-aligned starts, non-empty, sorted, disjoint, inside?
pub fn check_spans(spans: &[Span], len: u64) -> Result<(), String> {
    let mut previous_end = 0u64;
    for (i, (offset, n)) in spans.iter().enumerate() {
        let end = offset.checked_add(*n).ok_or_else(|| format!("span {i} overflows"))?;
        if !offset.is_multiple_of(PAGE) || *n == 0 || end > len || *offset < previous_end {
            return Err(format!("span {i} ({offset}+{n}) is unaligned, empty, out of order or outside the mapping of {len} bytes"));
        }
        previous_end = end;
    }
    Ok(())
}

/// The piece of the spans at position `pos` of their concatenation ("compact space"): `(offset in the mapping, bytes)`, at most
/// `max` bytes and never across the end of a span. `None` when `pos` is past the last byte (or `max` is 0). A sparse archive
/// is walked with this so that nothing is ever asked of a hole.
pub fn compact_piece(spans: &[Span], pos: u64, max: u64) -> Option<(u64, u64)> {
    let mut start = 0u64;
    for (offset, n) in spans {
        if pos < start + n {
            let inside = pos - start;
            let piece = (n - inside).min(max);
            return (piece > 0).then_some((offset + inside, piece));
        }
        start += n;
    }
    None
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use sys::{FdMapping, raise_memlock_soft};

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod sys {
    use super::{LockOutcome, PAGE};
    use std::io;
    use std::os::fd::{AsRawFd, BorrowedFd};

    /// A read-only `MAP_SHARED` mapping of a descriptor, held only for `mlock`, `mincore` and `madvise`.
    ///
    /// Invariants (the whole safety argument of this module):
    /// * `addr..addr+len` is a live mapping created by `mmap` in `map_readonly` and unmapped exactly once, in `Drop`;
    /// * no reference or slice into it is ever created: the pointer is only passed to system calls, so there is
    ///   nothing to dangle, alias or fault on (and the sealed memfd cannot shrink under it);
    /// * every range handed to a syscall is checked `offset + n <= len` and page aligned first.
    pub struct FdMapping {
        addr: *mut libc::c_void,
        len: usize,
        locked: u64,
        /// Ranges locked by `lock_ranges` (a sparse archive locks its extents only; the prefix counter above stays 0).
        locked_spans: Vec<(u64, u64)>,
    }

    // SAFETY: the pointer is an address-space handle used only by thread-safe system calls on an immutable mapping; it
    // is never dereferenced, so sharing it between threads cannot race.
    unsafe impl Send for FdMapping {}
    // SAFETY: see `Send`; all methods take `&self` and only issue syscalls, or `&mut self` for the lock counter.
    unsafe impl Sync for FdMapping {}

    /// Raise the soft `RLIMIT_MEMLOCK` to `to` (never above the hard limit).
    pub fn raise_memlock_soft(to: u64) -> io::Result<()> {
        let mut lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: `lim` is a valid, writable rlimit for the duration of the call.
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut lim) } != 0 {
            return Err(io::Error::last_os_error());
        }
        lim.rlim_cur = to.min(lim.rlim_max);
        // SAFETY: `lim` is a valid, initialized rlimit.
        if unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &lim) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    impl FdMapping {
        /// Map `len` bytes of `fd` read-only. `len` must be non-zero and the descriptor at least that long.
        pub fn map_readonly(fd: BorrowedFd<'_>, len: usize) -> io::Result<Self> {
            if len == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty mapping"));
            }
            // SAFETY: a fresh anonymous-address mapping request (null hint, no MAP_FIXED): it cannot replace any existing
            // mapping; `fd` is a live descriptor for the duration of the call; the result is checked against MAP_FAILED.
            let addr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd.as_raw_fd(), 0) };
            if addr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { addr, len, locked: 0, locked_spans: Vec::new() })
        }
        pub fn start(&self) -> u64 {
            self.addr as usize as u64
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
        fn range(&self, offset: u64, n: u64) -> io::Result<(*mut libc::c_void, usize)> {
            if !offset.is_multiple_of(PAGE)
                || n == 0
                || offset.checked_add(n).is_none_or(|end| end > self.len as u64)
                || usize::try_from(offset).is_err()
                || usize::try_from(n).is_err()
            {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "range outside the mapping"));
            }
            // SAFETY: `offset <= len` was checked, so the result stays inside (or one past) the mapping.
            Ok((unsafe { self.addr.cast::<u8>().add(offset as usize) }.cast(), n as usize))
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
                    return LockOutcome::Partial { locked: self.locked, wanted: total, why: "host memory guard refused the next chunk".into() };
                }
                let (ptr, n_usize) = match self.range(offset, n) {
                    Ok(r) => r,
                    Err(e) => return LockOutcome::Partial { locked: self.locked, wanted: total, why: e.to_string() },
                };
                // SAFETY: `ptr..ptr+n_usize` lies inside our live mapping (checked by `range`); mlock only faults/pins pages.
                if unsafe { libc::mlock(ptr, n_usize) } != 0 {
                    let e = io::Error::last_os_error();
                    return LockOutcome::Partial { locked: self.locked, wanted: total, why: format!("mlock: {e}") };
                }
                offset += n;
                self.locked = offset;
            }
            LockOutcome::Locked { bytes: self.locked }
        }
        /// Lock only `spans` (the extents a sparse archive holds), `chunk` bytes at a time, calling `allow(bytes_that_may_fault_in)` before
        /// each; stop at the first refusal. The holes between the spans are never touched: `mlock` of a hole in a shmem file
        /// allocates zero pages for it (the sparse copy would silently become the full 55 GB again), so a range outside the
        /// spans is not representable here. `check_spans` runs first. The counter `locked_bytes` is the sum of the locked spans.
        pub fn lock_ranges(&mut self, spans: &[super::Span], chunk: u64, mut allow: impl FnMut(u64) -> bool) -> LockOutcome {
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
                    if !allow(n) {
                        return LockOutcome::Partial { locked, wanted, why: "host memory guard refused the next chunk".into() };
                    }
                    let (ptr, n_usize) = match self.range(span_offset + done, n) {
                        Ok(r) => r,
                        Err(e) => return LockOutcome::Partial { locked, wanted, why: e.to_string() },
                    };
                    // SAFETY: `ptr..ptr+n_usize` lies inside our live mapping (checked by `range`); mlock only faults/pins pages.
                    if unsafe { libc::mlock(ptr, n_usize) } != 0 {
                        let e = io::Error::last_os_error();
                        return LockOutcome::Partial { locked, wanted, why: format!("mlock: {e}") };
                    }
                    self.locked_spans.push((span_offset + done, n));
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
                // SAFETY: the locked prefix `addr..addr+locked` lies inside our live mapping.
                let _ = unsafe { libc::munlock(self.addr, self.locked as usize) };
            }
            for (offset, n) in std::mem::take(&mut self.locked_spans) {
                if let Ok((ptr, n_usize)) = self.range(offset, n) {
                    // SAFETY: the span was locked by `lock_ranges` and lies inside our live mapping (checked by `range`).
                    let _ = unsafe { libc::munlock(ptr, n_usize) };
                }
            }
            self.locked = 0;
        }
        /// Which 4 KiB pages of `offset..offset+n` are in memory (`mincore`), one flag per page. For a descriptor the caller
        /// may not write, newer kernels report every page resident: use the smaps number for totals.
        pub fn incore(&self, offset: u64, n: u64) -> io::Result<Vec<bool>> {
            let (ptr, n_usize) = self.range(offset, n)?;
            let pages = n_usize.div_ceil(PAGE as usize);
            let mut vec = vec![0u8; pages];
            // SAFETY: `ptr..ptr+n_usize` lies inside our live mapping; `vec` has one byte per page of the range.
            if unsafe { libc::mincore(ptr, n_usize, vec.as_mut_ptr()) } != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(vec.into_iter().map(|b| b & 1 == 1).collect())
        }
        /// Bring `offset..offset+n` into memory (read faults, including from swap) without touching the bytes.
        pub fn populate(&self, offset: u64, n: u64) -> io::Result<()> {
            let (ptr, n_usize) = self.range(offset, n)?;
            // SAFETY: `ptr..ptr+n_usize` lies inside our live mapping; MADV_POPULATE_READ changes no contents.
            if unsafe { libc::madvise(ptr, n_usize, libc::MADV_POPULATE_READ) } != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Drop for FdMapping {
        fn drop(&mut self) {
            // SAFETY: `addr`/`len` are exactly what `mmap` returned/was given, and `drop` runs once; nothing borrows
            // the mapping (no references are ever created into it). munlock is implied by munmap.
            unsafe {
                libc::munmap(self.addr, self.len);
            }
        }
    }

    #[cfg(all(test, not(miri)))]
    mod tests {
        use super::*;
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
            let path = std::env::temp_dir().join(format!("leleka-memory-lock-{}-{:?}", std::process::id(), std::thread::current().id()));
            let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            f
        }

        #[test]
        fn maps_locks_inside_the_limit_and_reports_incore() {
            let f = file(64 * 4096);
            let mut m = FdMapping::map_readonly(f.as_fd(), 64 * 4096).unwrap();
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
            let mut m = FdMapping::map_readonly(f.as_fd(), 32 * 4096).unwrap();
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
            let m = FdMapping::map_readonly(f.as_fd(), 8 * 4096).unwrap();
            assert!(m.incore(4096, 8 * 4096).is_err());
            assert!(m.incore(1, 4096).is_err());
            assert!(m.populate(0, 0).is_err());
            assert!(m.populate(u64::MAX - 100, 4096).is_err());
            assert!(m.incore(0, 8 * 4096).is_ok());
        }

        #[test]
        fn an_empty_mapping_is_refused() {
            let f = file(4096);
            assert!(FdMapping::map_readonly(f.as_fd(), 0).is_err());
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
            let mut m = FdMapping::map_readonly(f.as_fd(), (256 * PAGE) as usize).unwrap();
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
            // the negative control of the test above: if this stopped allocating, the extents-only lock would no longer be needed
            let f = sparse_memfd(256, &[(10, 4), (100, 6)]);
            let mut m = FdMapping::map_readonly(f.as_fd(), (256 * PAGE) as usize).unwrap();
            let outcome = m.lock(64 * PAGE, |_| true);
            assert_eq!(outcome, LockOutcome::Locked { bytes: 256 * PAGE }, "{outcome:?}");
            assert_eq!(allocated(&f), 256 * PAGE, "mlock of a shmem hole allocates a zero page");
        }

        #[test]
        fn lock_ranges_refuses_spans_that_are_unaligned_overlapping_unsorted_or_outside_before_any_syscall() {
            let f = sparse_memfd(16, &[(0, 2)]);
            let mut m = FdMapping::map_readonly(f.as_fd(), (16 * PAGE) as usize).unwrap();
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
            let mut m = FdMapping::map_readonly(f.as_fd(), (64 * PAGE) as usize).unwrap();
            let spans = pages_to_spans(&[(0, 8), (32, 8)]);
            let mut calls = 0;
            let outcome = m.lock_ranges(&spans, 4 * PAGE, |_| {
                calls += 1;
                calls <= 3
            });
            assert!(matches!(outcome, LockOutcome::Partial { locked, wanted, .. } if locked == 12 * PAGE && wanted == 16 * PAGE), "{outcome:?}");
            assert_eq!(m.locked_bytes(), 12 * PAGE);
            m.unlock();
            assert_eq!(m.locked_bytes(), 0);
            assert_eq!(allocated(&f), 16 * PAGE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(cap: Option<u64>, lck: u64) -> ProcStatus {
        ProcStatus { cap_eff: cap, vm_lck: Some(lck), ..ProcStatus::default() }
    }
    const G: u64 = 1 << 30;

    #[test]
    fn the_5090_server_default_limit_cannot_lock_the_55gb_archive_and_says_how_to() {
        // para@homelab: soft = hard = 8 MiB, no CAP_IPC_LOCK
        let d = plan_lock(LockMode::Try, 55 * G, Some((8 << 20, 8 << 20)), &status(Some(0), 8 << 10));
        let LockDecision::Insufficient { need, soft, hard, advice } = d else { panic!("{d:?}") };
        assert!(need > 55 * G && soft == 8 << 20 && hard == 8 << 20);
        let text = advice.join("\n");
        assert!(text.contains("LimitMEMLOCK=infinity") && text.contains("CAP_IPC_LOCK") && text.contains("MADV_POPULATE_READ"), "{text}");
    }

    #[test]
    fn unlimited_limits_or_the_capability_allow_the_lock() {
        assert_eq!(plan_lock(LockMode::Try, 55 * G, Some((u64::MAX, u64::MAX)), &status(Some(0), 0)), LockDecision::Attempt { raise_soft_to: None });
        assert_eq!(plan_lock(LockMode::Try, 55 * G, Some((8 << 20, 8 << 20)), &status(Some(CAP_IPC_LOCK_BIT), 0)), LockDecision::Attempt { raise_soft_to: None });
        assert_eq!(plan_lock(LockMode::Try, 55 * G, None, &status(None, 0)), LockDecision::Attempt { raise_soft_to: None }, "unknown limits: try and see");
    }

    #[test]
    fn a_hard_limit_that_covers_it_lifts_the_soft_one_first() {
        let d = plan_lock(LockMode::Try, 55 * G, Some((8 << 20, u64::MAX)), &status(Some(0), 0));
        assert_eq!(d, LockDecision::Attempt { raise_soft_to: Some(55 * G) });
    }

    #[test]
    fn spans_are_checked_summed_and_walked_in_compact_space() {
        let p = PAGE;
        let spans = [(2 * p, 3 * p), (10 * p, 2 * p), (20 * p, p + 100)];
        assert_eq!(spans_bytes(&spans), 6 * p + 100);
        assert!(check_spans(&spans, 21 * p + 100).is_ok());
        assert!(check_spans(&spans, 21 * p + 99).is_err(), "the last span ends past the mapping");
        assert!(check_spans(&[], 0).is_ok());
        assert!(check_spans(&[(1, p)], 10 * p).is_err() && check_spans(&[(0, 0)], p).is_err());
        assert!(check_spans(&[(0, 2 * p), (p, p)], 10 * p).is_err() && check_spans(&[(4 * p, p), (0, p)], 10 * p).is_err());
        // compact space: positions 0..3p are the first span, 3p..5p the second, 5p.. the third
        assert_eq!(compact_piece(&spans, 0, u64::MAX), Some((2 * p, 3 * p)));
        assert_eq!(compact_piece(&spans, p, p), Some((3 * p, p)));
        assert_eq!(compact_piece(&spans, 3 * p - 10, 100), Some((5 * p - 10, 10)), "never across the end of a span");
        assert_eq!(compact_piece(&spans, 3 * p, 5 * p), Some((10 * p, 2 * p)));
        assert_eq!(compact_piece(&spans, 5 * p, 1), Some((20 * p, 1)));
        assert_eq!(compact_piece(&spans, 6 * p + 100, 1), None);
        assert_eq!(compact_piece(&spans, 0, 0), None);
        // walking the whole compact space with a small step visits every byte exactly once and nothing outside the spans
        let (mut pos, mut seen) = (0u64, 0u64);
        while let Some((offset, n)) = compact_piece(&spans, pos, 3000) {
            assert!(spans.iter().any(|&(o, l)| offset >= o && offset + n <= o + l), "{offset}+{n} left the spans");
            pos += n;
            seen += n;
        }
        assert_eq!(seen, spans_bytes(&spans));
    }

    #[test]
    fn off_never_locks() {
        assert_eq!(plan_lock(LockMode::Off, 1, Some((u64::MAX, u64::MAX)), &status(None, 0)), LockDecision::Off);
        assert_eq!(LockMode::parse("require"), Some(LockMode::Require));
        assert_eq!(LockMode::parse("nope"), None);
    }

    #[test]
    fn already_locked_pages_count_against_the_limit() {
        let d = plan_lock(LockMode::Try, 4 * G, Some((6 * G, 6 * G)), &status(Some(0), 3 * G));
        assert!(matches!(d, LockDecision::Insufficient { .. }), "{d:?}");
    }

    #[test]
    fn residency_is_read_from_the_mapping_that_starts_at_our_address() {
        let smaps = "7f0000000000-7f0100000000 r--s 00000000 00:01 4242 /memfd:kar-archive (deleted)\nSize: 4194304 kB\nRss: 4000000 kB\nSwap: 194304 kB\nLocked: 0 kB\n";
        let r = residency_from_smaps(smaps, 0x7f00_0000_0000, 1 << 30).unwrap();
        assert_eq!((r.swapped_bytes, r.rss_bytes), (194_304 * 1024, 4_000_000 * 1024));
        assert!(residency_from_smaps(smaps, 0x1000, 1).is_none());
        assert!(residency_from_smaps(smaps, 0x7f00_0000_0000, 1 << 40).is_none(), "a smaller mapping is not ours");
    }
}
