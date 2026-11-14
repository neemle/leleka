//! Opt-in huge pages for the resident expert banks (`LELEKA_HUGEPAGES`, claude/hugepages).
//!
//! The server form of the expert source (`load_resident_expert_source`) copies the 144 routed-expert tensors of shard 0
//! (about 50 GB) into RAM. The CPU expert pool reads them at random and the GPU reads them over PCIe (the banks are
//! registered with `cuMemHostRegister`, and the GPU sits behind the IOMMU in translated `DMA-FQ` mode on rnr5090), so
//! with 4 KiB pages both walk a page table per 4 KiB. Vanilla Strata asks for transparent huge pages on its arena.
//!
//! `LELEKA_HUGEPAGES=on` places every bank in its own 2 MiB-aligned anonymous mapping instead of a heap `Vec`:
//! * `MAP_HUGETLB | MAP_HUGE_2MB` when the host has free hugetlbfs pages for the bank (`HugePages_Free`; nothing is
//!   reserved here, a failed mapping falls through);
//! * otherwise transparent huge pages: `MADV_HUGEPAGE` on the range (THP `enabled=madvise` honours it, `defrag=madvise`
//!   lets the fault compact) and `MADV_POPULATE_WRITE` to fault the whole range in before the file is read into it.
//!
//! [`settle`] (called by the stack after the bank load and the shard page-cache drop, before the banks are page-locked)
//! reports the coverage from `/proc/self/smaps` and, when some 2 MiB ranges fell back to 4 KiB pages, asks the kernel
//! to
//! collapse them synchronously (`MADV_COLLAPSE`, Linux 6.1+, independent of the THP sysfs knobs; best effort).
//!
//! `LELEKA_HUGEPAGES=thp` skips the hugetlbfs attempt. `LELEKA_BANK_THP=on` (the older claude/decode-parity knob, which
//! only
//! advised the unaligned heap `Vec`) now selects `thp` too. Off by default. The bytes are the file's either way: this
//! changes where the banks live, never what they hold. No system setting is read-write here.
#![allow(unsafe_code)]

/// Huge-page placement of the resident banks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// Heap copies (the default).
    Off,
    /// hugetlbfs pages when free, else transparent huge pages.
    On,
    /// Transparent huge pages only.
    Thp,
}

/// The mode of this process (`LELEKA_HUGEPAGES` = `on` | `thp` | `off`; unset = `off`, or `thp` with
/// `LELEKA_BANK_THP=on`).
pub fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            return Mode::Off;
        }
        match crate::settings::huge_pages_text().as_deref() {
            Some("on") => Mode::On,
            Some("thp") => Mode::Thp,
            Some("off") => Mode::Off,
            Some(other) if !other.is_empty() => {
                eprintln!("leleka-hugepages: unknown LELEKA_HUGEPAGES={other:?} (on | thp | off): off");
                Mode::Off
            }
            _ if crate::settings::bank_thp_on() => Mode::Thp,
            _ => Mode::Off,
        }
    })
}

#[cfg(target_os = "linux")]
pub(crate) use linux::HugeBuffer;
#[cfg(target_os = "linux")]
pub use linux::{Coverage, coverage, settle};

/// Not Linux: nothing is placed, nothing to report.
#[cfg(not(target_os = "linux"))]
pub fn settle() -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{Mode, mode};
    use std::sync::Mutex;

    const HUGE: usize = 2 << 20;

    /// Every live huge-page buffer: (base, mapped length, hugetlbfs).
    static LIVE: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());

    /// One bank's storage: a private anonymous mapping, 2 MiB-aligned, `len` bytes used of `map_len` mapped.
    /// Unmapped on drop. Only the owner writes it (once, while loading); afterwards it is read-only by contract.
    pub(crate) struct HugeBuffer {
        base: usize,
        map_len: usize,
        len: usize,
        hugetlb: bool,
    }

    fn round_up(value: usize, to: usize) -> Option<usize> {
        value.checked_add(to - 1).map(|v| v & !(to - 1))
    }

    fn invalid_input() -> std::io::Error {
        std::io::Error::from(std::io::ErrorKind::InvalidInput)
    }

    /// A fresh private anonymous read-write mapping of `len` bytes (the kernel picks the address); returns its start.
    fn map_anonymous(len: usize) -> std::io::Result<usize> {
        // SAFETY: a fresh private anonymous mapping; the kernel picks the address; nothing is replaced.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(p as usize)
    }

    /// `HugePages_Free` x `Hugepagesize` of `/proc/meminfo` (0 when absent or unreadable).
    fn hugetlb_free_bytes() -> usize {
        let Ok(text) = std::fs::read_to_string("/proc/meminfo") else { return 0 };
        let field = |name: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(name))
                .and_then(|r| r.split_whitespace().next())
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
        };
        if field("Hugepagesize:") != 2048 {
            return 0;
        }
        field("HugePages_Free:").saturating_mul(HUGE)
    }

    impl HugeBuffer {
        /// A zeroed, faulted-in buffer of `len` bytes (`len > 0`), or the OS error. The caller fills every byte.
        pub(crate) fn allocate(len: usize) -> std::io::Result<Self> {
            if len == 0 || mode() == Mode::Off {
                return Err(invalid_input());
            }
            if mode() == Mode::On
                && let Some(buffer) = Self::allocate_hugetlb(len)?
            {
                return Ok(buffer);
            }
            Self::allocate_thp(len)
        }

        /// A `MAP_HUGETLB` mapping when the host has enough free hugetlbfs pages and the kernel grants it, else `None`.
        fn allocate_hugetlb(len: usize) -> std::io::Result<Option<Self>> {
            let map_len = round_up(len, HUGE).ok_or_else(invalid_input)?;
            if hugetlb_free_bytes() < map_len {
                return Ok(None);
            }
            // SAFETY: a fresh private anonymous mapping; the kernel picks the address; nothing is replaced.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE
                        | libc::MAP_ANONYMOUS
                        | libc::MAP_HUGETLB
                        | libc::MAP_HUGE_2MB
                        | libc::MAP_POPULATE,
                    -1,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                return Ok(None);
            }
            Ok(Some(Self::register(p as usize, map_len, len, true)))
        }

        /// A 2 MiB-aligned anonymous mapping advised for transparent huge pages and faulted in.
        fn allocate_thp(len: usize) -> std::io::Result<Self> {
            let map_len = round_up(len, rustix::param::page_size()).ok_or_else(invalid_input)?;
            let reserve = map_len.checked_add(HUGE).ok_or_else(invalid_input)?;
            let start = map_anonymous(reserve)?;
            let base = round_up(start, HUGE).ok_or_else(invalid_input)?;
            let (head, tail) = (base - start, reserve - (base - start) - map_len);
            // SAFETY: both trims lie inside the mapping just made and outside [base, base + map_len); page-aligned.
            unsafe {
                if head > 0 {
                    libc::munmap(start as *mut libc::c_void, head);
                }
                if tail > 0 {
                    libc::munmap((base + map_len) as *mut libc::c_void, tail);
                }
            }
            let buffer = Self::register(base, map_len, len, false);
            buffer.advise_and_populate()?;
            Ok(buffer)
        }

        fn advise_and_populate(&self) -> std::io::Result<()> {
            let (base, map_len) = (self.base, self.map_len);
            // SAFETY: advice over our own live mapping; MADV_HUGEPAGE changes no contents (EINVAL without THP support:
            // ignored).
            unsafe {
                libc::madvise(base as *mut libc::c_void, map_len, libc::MADV_HUGEPAGE);
            }
            // Fault everything in now (huge where the kernel can), so the file read below copies into resident pages.
            // SAFETY: our own live writable mapping; populating writes no data (anonymous pages read as zero).
            if unsafe { libc::madvise(base as *mut libc::c_void, map_len, libc::MADV_POPULATE_WRITE) } != 0 {
                let error = std::io::Error::last_os_error();
                if error.raw_os_error() != Some(libc::EINVAL) {
                    return Err(error); // ENOMEM and friends: the buffer drops and unmaps
                }
            }
            Ok(())
        }
        fn register(base: usize, map_len: usize, len: usize, hugetlb: bool) -> Self {
            LIVE.lock().unwrap_or_else(|p| p.into_inner()).push((base, map_len, hugetlb));
            Self { base, map_len, len, hugetlb }
        }
        #[cfg(test)]
        pub(crate) fn mapped_len(&self) -> usize {
            self.map_len
        }
        /// The memory this buffer commits for the bank budget: `len` for THP (the same pages a heap copy of `len` bytes
        /// touches, the tail page included), the whole 2 MiB-rounded mapping for hugetlbfs pages.
        pub(crate) fn charged_len(&self) -> usize {
            if self.hugetlb { self.map_len } else { self.len }
        }
        pub(crate) fn as_slice(&self) -> &[u8] {
            // SAFETY: `base..base + map_len` is our live mapping and `len <= map_len`; anonymous memory is initialised
            // (zero or written).
            unsafe { std::slice::from_raw_parts(self.base as *const u8, self.len) }
        }
        pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: as `as_slice`, and `&mut self` makes this the only borrow.
            unsafe { std::slice::from_raw_parts_mut(self.base as *mut u8, self.len) }
        }
    }
    impl Drop for HugeBuffer {
        fn drop(&mut self) {
            LIVE.lock().unwrap_or_else(|p| p.into_inner()).retain(|e| e.0 != self.base);
            // SAFETY: the exact base/length of our mapping; no borrow of its slice outlives `self`.
            unsafe {
                libc::munmap(self.base as *mut libc::c_void, self.map_len);
            }
        }
    }

    /// Huge-page coverage of the live bank buffers, from `/proc/self/smaps`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Coverage {
        pub buffers: usize,
        pub mapped_bytes: u64,
        /// Transparent huge pages (`AnonHugePages`) of the mappings that hold the buffers.
        pub thp_bytes: u64,
        /// hugetlbfs pages (`Private_Hugetlb`) of those mappings.
        pub hugetlb_bytes: u64,
    }

    /// Coverage now (`None` when no buffer is live or smaps is unreadable).
    pub fn coverage() -> Option<Coverage> {
        let live = LIVE.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if live.is_empty() {
            return None;
        }
        let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
        let mut out = Coverage {
            buffers: live.len(),
            mapped_bytes: live.iter().map(|e| e.1 as u64).sum(),
            ..Coverage::default()
        };
        add_smaps_totals(&smaps, &live, &mut out);
        Some(out)
    }

    /// Adds the huge-page fields of the smaps entries that overlap a live buffer.
    fn add_smaps_totals(smaps: &str, live: &[(usize, usize, bool)], out: &mut Coverage) {
        let mut inside = false;
        for line in smaps.lines() {
            let mut words = line.split_whitespace();
            let Some(first) = words.next() else { continue };
            if let Some((a, b)) = smaps_range(first) {
                inside = live.iter().any(|&(base, len, _)| a < base + len && base < b);
                continue;
            }
            if inside {
                let mut kib = || words.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024;
                match first {
                    "AnonHugePages:" => out.thp_bytes += kib(),
                    "Private_Hugetlb:" => out.hugetlb_bytes += kib(),
                    _ => {}
                }
            }
        }
    }

    /// The address range of a smaps entry header (`start-end perms ...`); `None` for any other line.
    fn smaps_range(first: &str) -> Option<(usize, usize)> {
        let (a, b) = first.split_once('-').filter(|_| !first.ends_with(':'))?;
        Some((usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?))
    }

    fn gib(bytes: u64) -> f64 {
        bytes as f64 / (1u64 << 30) as f64
    }
    fn line(label: &str, c: &Coverage) -> String {
        let huge = c.thp_bytes + c.hugetlb_bytes;
        format!(
            concat!(
                "leleka-hugepages: {}: {} bank buffers {:.2} GiB, huge {:.2} GiB ",
                "({:.1} %; THP {:.2}, hugetlbfs {:.2})"
            ),
            label,
            c.buffers,
            gib(c.mapped_bytes),
            gib(huge),
            100.0 * huge as f64 / c.mapped_bytes.max(1) as f64,
            gib(c.thp_bytes),
            gib(c.hugetlb_bytes)
        )
    }

    /// Report the coverage and collapse the 2 MiB ranges that fell back to 4 KiB pages (`MADV_COLLAPSE`, synchronous,
    /// best
    /// effort). Call before the banks are page-locked (a pinned page cannot be collapsed). `None` when nothing is
    /// placed.
    pub fn settle() -> Option<String> {
        if mode() == Mode::Off {
            return None;
        }
        let before = coverage()?;
        let mut text = line("after fill", &before);
        let aligned: u64 = thp_ranges().iter().map(|r| r.1 as u64).sum();
        if before.thp_bytes < aligned {
            // Measurement timer, not decision logic (instant-now exception in architecture.json).
            let t = std::time::Instant::now();
            let (failed, last_error) = collapse(&thp_ranges());
            let after = coverage().unwrap_or(before);
            text.push_str(&format!(
                "\n{}; MADV_COLLAPSE {:.2} s, {failed} buffers incomplete (last errno {last_error})",
                line("after collapse", &after),
                t.elapsed().as_secs_f64()
            ));
        }
        Some(text)
    }

    /// The (base, whole-2-MiB-pages length) of every live transparent-huge-page buffer.
    fn thp_ranges() -> Vec<(usize, usize)> {
        let live = LIVE.lock().unwrap_or_else(|p| p.into_inner());
        live.iter().filter(|e| !e.2).map(|e| (e.0, e.1 & !(HUGE - 1))).collect()
    }

    /// Asks the kernel to collapse each range into huge pages; returns (ranges that failed, last errno).
    fn collapse(ranges: &[(usize, usize)]) -> (usize, i32) {
        // linux/mman-common.h MADV_COLLAPSE = 25 (6.1+). Spelled out because libc 0.2.190 does not define it for the
        // musl targets
        // (the static CLI build failed to compile); glibc's libc::MADV_COLLAPSE has the same value.
        const MADV_COLLAPSE: libc::c_int = 25;
        let mut failed = 0usize;
        let mut last_error = 0i32;
        for &(base, len) in ranges.iter().filter(|r| r.1 > 0) {
            // SAFETY: advice over a live mapping of ours; MADV_COLLAPSE copies pages into a huge page without changing
            // contents.
            if unsafe { libc::madvise(base as *mut libc::c_void, len, MADV_COLLAPSE) } != 0 {
                failed += 1;
                last_error = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            }
        }
        (failed, last_error)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The buffer is aligned, zeroed, writable, sized as asked, reported by `coverage`, and gone after drop.
        #[test]
        fn huge_buffer_is_aligned_zeroed_and_tracked() {
            if mode() == Mode::Off {
                // The mode is fixed per process by the environment; the allocation refuses when off.
                assert!(HugeBuffer::allocate(4096).is_err());
                return;
            }
            let len = 5 * HUGE + 12345;
            let mut b = HugeBuffer::allocate(len).unwrap();
            assert_eq!(b.as_slice().len(), len);
            assert_eq!(b.base % HUGE, 0);
            assert!(b.mapped_len() >= len);
            assert!(b.as_slice().iter().all(|&x| x == 0));
            b.as_mut_slice()[len - 1] = 7;
            assert_eq!(b.as_slice()[len - 1], 7);
            let c = coverage().unwrap();
            assert!(c.buffers >= 1 && c.mapped_bytes >= len as u64);
            let base = b.base;
            drop(b);
            assert!(LIVE.lock().unwrap().iter().all(|e| e.0 != base));
        }
    }
}
