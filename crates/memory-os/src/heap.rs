//! Giving freed heap memory back to the kernel.
//!
//! glibc serves allocations below its (dynamic, up to 32 MiB) mmap threshold from the heap arenas and keeps freed pages
//! there: evicting 4 GiB of 29 MB prefix-cache blocks would leave the process RSS, and so `MemAvailable`, unchanged,
//! and the shed would not help the host at all. `trim` hands the free pages of every arena back (`malloc_trim(0)`), and
//! is called after an eviction. On other allocators or platforms it does nothing.

/// `LELEKA_MEMORY_NO_TRIM=1` turns `trim` into a no-op (for the A/B of what the trim buys).
#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
fn trim_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("LELEKA_MEMORY_NO_TRIM").is_ok_and(|v| v == "1"))
}

/// glibc allocator totals (`mallinfo2`, summed over all arenas), bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct HeapStats {
    /// Non-mmapped space obtained from the system (heap arenas).
    pub arena: u64,
    /// Bytes in use by the program.
    pub in_use: u64,
    /// Free bytes the allocator holds inside its arenas (what a trim can give back, and what fragmentation hides).
    pub free: u64,
    /// Bytes in mmapped chunks (large allocations: returned to the OS at free).
    pub mmapped: u64,
    /// Top-most releasable space.
    pub releasable: u64,
}

/// Allocator statistics, `None` off glibc.
#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
#[allow(unsafe_code)]
pub fn stats() -> Option<HeapStats> {
    // SAFETY: `mallinfo2` takes no arguments and returns a plain struct by value; it reads the allocator's counters
    // under its locks.
    let m = unsafe { libc::mallinfo2() };
    Some(HeapStats {
        arena: m.arena as u64,
        in_use: m.uordblks as u64,
        free: m.fordblks as u64,
        mmapped: m.hblkhd as u64,
        releasable: m.keepcost as u64,
    })
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")))]
pub fn stats() -> Option<HeapStats> {
    None
}

/// Return free heap pages to the OS. Returns whether anything was attempted.
#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
#[allow(unsafe_code)]
pub fn trim() -> bool {
    if trim_disabled() {
        return false;
    }
    // SAFETY: `malloc_trim` takes no pointers; it walks the allocator's own free lists under the allocator's locks and
    // releases whole free pages with madvise. It is safe to call from any thread at any time.
    unsafe {
        libc::malloc_trim(0);
    }
    true
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")))]
pub fn trim() -> bool {
    false
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg_attr(miri, ignore = "foreign function")]
    fn trim_is_callable_and_reports_what_it_did() {
        let block = vec![1u8; 8 << 20];
        assert_eq!(block[block.len() / 2], 1);
        drop(block);
        let attempted = super::trim();
        assert_eq!(attempted, cfg!(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")));
        if let Some(s) = super::stats() {
            assert!(s.in_use > 0 && s.arena + s.mmapped > 0, "{s:?}");
        }
    }
}
