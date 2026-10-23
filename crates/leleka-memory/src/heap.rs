//! Giving freed heap memory back to the kernel.
//!
//! glibc serves allocations below its (dynamic, up to 32 MiB) mmap threshold from the heap arenas and keeps freed pages there: evicting 4 GiB
//! of 29 MB prefix-cache blocks would leave the process RSS, and so `MemAvailable`, unchanged, and the shed would not help the
//! host at all. `trim` hands the free pages of every arena back (`malloc_trim(0)`), and is called after an eviction. On other
//! allocators or platforms it does nothing.

/// Return free heap pages to the OS. Returns whether anything was attempted.
#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
#[allow(unsafe_code)]
pub fn trim() -> bool {
    // SAFETY: `malloc_trim` takes no pointers; it walks the allocator's own free lists under the allocator's locks and releases whole
    // free pages with madvise. It is safe to call from any thread at any time.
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
    }
}
