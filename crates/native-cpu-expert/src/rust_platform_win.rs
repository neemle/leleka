//! Windows x86_64 counterpart of `rust_platform.rs`: worker stack, physical-core list, thread affinity and the
//! page-cache read-ahead hint. Same function names and signatures as the Linux module, which `lib.rs` swaps out with
//! `#[cfg_attr(windows, path = "rust_platform_win.rs")]`.
//!
//! * Affinity is a 64-bit mask of the processor group the process starts in (this port targets machines with at most
//!   64 logical processors; a larger machine simply uses its first group). `current_affinity` returns the mask in
//!   word 0 of the same 16-word array the Linux code uses.
//! * `will_need` is `PrefetchVirtualMemory`: the memory manager starts reading a file-mapped range in the background.
//!   Advice only; failure changes nothing.
//! * `cores` lists the first logical processor of every physical core (SMT siblings are skipped), like the Linux
//!   topology-id based list.
use super::{Error, Result};
use windows_sys::Win32::System::{
    Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY},
    SystemInformation::{GetLogicalProcessorInformation, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION},
    Threading::{GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask},
};

/// Stack of the native worker threads: the workers' kernels keep their scratch on the heap, 2 MiB is the stack the
/// coordinator thread already uses.
pub(super) fn stack_size() -> Result<usize> {
    Ok(2 * 1024 * 1024)
}

/// The process affinity mask (bit i = logical processor i), `None` when the call fails.
fn process_mask() -> Option<usize> {
    let (mut process, mut system) = (0usize, 0usize);
    // SAFETY: the current-process pseudo handle and two writable words.
    (unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } != 0 && process != 0)
        .then_some(process)
}

/// Pure: the first set bit of every group of sibling bits (`cores` are the per-physical-core masks), restricted to
/// `allowed`.
pub(super) fn first_of_each_core(core_masks: &[usize], allowed: usize) -> Vec<i32> {
    let mut out: Vec<i32> = core_masks
        .iter()
        .filter_map(|mask| {
            let usable = mask & allowed;
            (usable != 0).then(|| usable.trailing_zeros() as i32)
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Masks of the logical processors of every physical core (`GetLogicalProcessorInformation`, `RelationProcessorCore`).
pub(super) fn physical_core_masks() -> Vec<usize> {
    let mut bytes = 0u32;
    // SAFETY: a size query: a null buffer with a zero length; the call reports the needed length.
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
    let entry = std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    if bytes == 0 || bytes as usize % entry != 0 {
        return Vec::new();
    }
    // SAFETY: an all-zero SYSTEM_LOGICAL_PROCESSOR_INFORMATION is a valid value (integers and a union of integers).
    let mut buffer: Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> =
        (0..bytes as usize / entry).map(|_| unsafe { std::mem::zeroed() }).collect();
    // SAFETY: `buffer` has exactly `bytes` writable bytes.
    if unsafe { GetLogicalProcessorInformation(buffer.as_mut_ptr(), &mut bytes) } == 0 {
        return Vec::new();
    }
    buffer.iter().filter(|e| e.Relationship == RelationProcessorCore).map(|e| e.ProcessorMask).collect()
}

pub(super) fn cores(skip_first: bool) -> Vec<i32> {
    let allowed = process_mask().unwrap_or(usize::MAX);
    let masks = physical_core_masks();
    let mut physical = if masks.is_empty() {
        (0..usize::BITS as i32).filter(|bit| allowed & (1usize << bit) != 0).collect()
    } else {
        first_of_each_core(&masks, allowed)
    };
    if skip_first && !physical.is_empty() {
        physical.remove(0);
    }
    physical
}

/// `PrefetchVirtualMemory` over `[addr, addr+len)` rounded out to pages: advice only, it never reads or writes the
/// range through a Rust reference, so any address is memory-safe (an unmapped range just fails).
pub fn advise_will_need(addr: usize, len: usize) {
    if len == 0 {
        return;
    }
    let page = 4096usize;
    let start = addr & !(page - 1);
    let Some(end) = addr.checked_add(len) else { return };
    let mut range =
        WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: start as *mut core::ffi::c_void, NumberOfBytes: end - start };
    // SAFETY: one live range entry; PrefetchVirtualMemory only schedules paging I/O for the current process.
    unsafe {
        let _ = PrefetchVirtualMemory(GetCurrentProcess(), 1, &mut range, 0);
    }
}

pub(super) fn will_need(bytes: &[u8]) {
    if !bytes.is_empty() {
        advise_will_need(bytes.as_ptr() as usize, bytes.len());
    }
}

/// The calling thread's affinity mask (to restore after `pin`). Windows has no getter: set the process mask, which
/// returns the previous one, and put that back.
pub(super) fn current_affinity() -> Option<[usize; 16]> {
    let process = process_mask()?;
    // SAFETY: the current-thread pseudo handle; the mask is a subset of the process mask.
    let previous = unsafe { SetThreadAffinityMask(GetCurrentThread(), process) };
    if previous == 0 {
        return None;
    }
    // SAFETY: restores the mask the thread had a moment ago.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), previous) };
    let mut set = [0usize; 16];
    set[0] = previous;
    Some(set)
}

pub(super) fn restore_affinity(set: &[usize; 16]) {
    if set[0] != 0 {
        // SAFETY: as `pin`; a refusal leaves the thread where it is.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), set[0]) };
    }
}

pub(super) fn pin(core: i32) {
    if !(0..usize::BITS as i32).contains(&core) {
        return;
    }
    // Original ignores an OS refusal of the affinity; it does not change the math.
    // SAFETY: the current-thread pseudo handle and a single-bit mask.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << core) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smt_siblings_collapse_to_the_first_processor_of_the_core() {
        // 4 cores x 2 threads: (0,1) (2,3) (4,5) (6,7)
        let masks = [0b11, 0b1100, 0b11_0000, 0b1100_0000];
        assert_eq!(first_of_each_core(&masks, usize::MAX), vec![0, 2, 4, 6]);
        // core 1 is outside the affinity; core 2 keeps only its second thread
        assert_eq!(first_of_each_core(&masks, 0b1110_0011), vec![0, 5, 6]);
    }

    #[test]
    fn the_host_reports_cores_and_pinning_round_trips() {
        let cores = cores(false);
        assert!(!cores.is_empty());
        let saved = current_affinity().expect("affinity readable");
        pin(cores[0]);
        assert_eq!(current_affinity().unwrap()[0], 1usize << cores[0]);
        restore_affinity(&saved);
        assert_eq!(current_affinity().unwrap()[0], saved[0]);
        advise_will_need(cores.as_ptr() as usize, 8);
    }
}
