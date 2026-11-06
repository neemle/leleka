//! Linux x86_64 Original topology, affinity and actual stack admission.
use super::{Error, Result};
#[repr(C)]
struct Limit {
    current: u64,
    max: u64,
}
#[repr(C, align(8))]
struct Attr {
    words: [usize; 7],
}
unsafe extern "C" {
    fn getrlimit(resource: i32, limit: *mut Limit) -> i32;
    fn pthread_getattr_default_np(attr: *mut Attr) -> i32;
    fn pthread_attr_getstacksize(attr: *const Attr, size: *mut usize) -> i32;
    fn pthread_attr_destroy(attr: *mut Attr) -> i32;
    fn sched_getaffinity(pid: i32, bytes: usize, set: *mut usize) -> i32;
    fn pthread_self() -> usize;
    fn pthread_setaffinity_np(thread: usize, bytes: usize, set: *const usize) -> i32;
    fn pthread_getaffinity_np(thread: usize, bytes: usize, set: *mut usize) -> i32;
    fn sysconf(name: i32) -> i64;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
}
/// True when the soft stack limit is a finite value of at most 8 MiB.
fn check_stack_limit(current: u64) -> bool {
    current != 0 && current != u64::MAX && current <= 8 * 1024 * 1024
}
/// True when the default thread stack size is nonzero and at most 8 MiB.
fn check_stack_size(size: usize) -> bool {
    size != 0 && size <= 8 * 1024 * 1024
}
/// True when `getrlimit(RLIMIT_STACK)` succeeds and the soft limit passes `check_stack_limit`.
#[cfg(target_env = "gnu")]
fn stack_limit_admitted() -> bool {
    let mut limit = Limit { current: 0, max: 0 };
    // SAFETY: `limit` is a live, writable local of the exact glibc layout (struct rlimit = 2*u64).
    let failed = unsafe { getrlimit(3, &mut limit) } != 0;
    !failed && check_stack_limit(limit.current)
}
/// The default thread stack size of the process (glibc default attributes), when readable and admitted.
#[cfg(target_env = "gnu")]
fn default_stack_size() -> Option<usize> {
    let mut attr = Attr { words: [0; 7] };
    // SAFETY: `attr` is a live, writable local of the exact glibc layout (pthread_attr_t = 56 bytes, align 8).
    if unsafe { pthread_getattr_default_np(&mut attr) } != 0 {
        return None;
    }
    let mut size = 0;
    // SAFETY: `attr` was filled by the successful getattr above and is destroyed exactly once, here; `size` is a live
    // writable word.
    let (query, release) = unsafe { (pthread_attr_getstacksize(&attr, &mut size), pthread_attr_destroy(&mut attr)) };
    (query == 0 && release == 0 && check_stack_size(size)).then_some(size)
}
pub(super) fn stack_size() -> Result<usize> {
    #[cfg(not(target_env = "gnu"))]
    {
        return Err(Error::Unsupported);
    }
    #[cfg(target_env = "gnu")]
    {
        if !stack_limit_admitted() {
            return Err(Error::Unsupported);
        }
        default_stack_size().ok_or(Error::Unsupported)
    }
}
/// The leading number of the text of a sysfs file (`topology/core_id`, `cpu_capacity`), -1 when there is none.
pub(super) fn parse_leading_number(text: &str) -> i64 {
    text.split_whitespace().next().and_then(|word| word.parse().ok()).unwrap_or(-1)
}
fn read_cpu(cpu: i32, key: &str) -> i64 {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{key}"))
        .map_or(-1, |text| parse_leading_number(&text))
}
/// The logical CPUs set in a `cpu_set_t`-sized mask, ascending.
pub(super) fn mask_cpus(set: &[usize; 16]) -> Vec<i32> {
    (0..1024).filter(|i| set[i / 64] & (1usize << (i % 64)) != 0).map(|i| i as i32).collect()
}
/// The logical CPUs this process may run on: its affinity mask, else every CPU `sysconf` counts.
fn allowed_cpus() -> Vec<i32> {
    let mut set = [0usize; 16];
    // SAFETY: initialized Linux cpu_set_t-sized mask, no pointer retention.
    if unsafe { sched_getaffinity(0, std::mem::size_of_val(&set), set.as_mut_ptr()) } == 0 {
        return mask_cpus(&set);
    }
    // SAFETY: `sysconf` takes an integer name and touches no memory of this process (84 = _SC_NPROCESSORS_CONF).
    let n = unsafe { sysconf(84) };
    (0..n.max(0)).map(|i| i as i32).collect()
}
/// The first logical CPU of every (package, core) pair, in the order of `allowed`; a CPU whose ids are unreadable
/// (negative) counts as a core of its own. `ids_of` gives the (package, core) ids of a CPU.
pub(super) fn first_cpu_of_each_core(allowed: &[i32], ids_of: impl Fn(i32) -> (i64, i64)) -> Vec<i32> {
    let mut seen = Vec::new();
    let mut physical = Vec::new();
    for &cpu in allowed {
        let key = ids_of(cpu);
        if key.0 >= 0 && key.1 >= 0 {
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
        }
        physical.push(cpu);
    }
    physical
}
pub(super) fn cores(skip_first: bool) -> Vec<i32> {
    let allowed = allowed_cpus();
    let mut physical =
        first_cpu_of_each_core(&allowed, |cpu| (read_cpu(cpu, "physical_package_id"), read_cpu(cpu, "core_id")));
    if skip_first && !physical.is_empty() {
        physical.remove(0);
    }
    physical
}
/// `madvise(MADV_WILLNEED)` over the pages of `bytes`: the kernel starts reading a file-mapped range in the
/// background (expert_source.cpp `warm`). Advice only; a failure changes nothing.
/// `madvise(MADV_WILLNEED)` over `[addr, addr+len)` rounded out to pages: advice only, it never reads or
/// writes the range, so any address is memory-safe (an unmapped range just fails).
pub fn advise_will_need(addr: usize, len: usize) {
    if len == 0 {
        return;
    }
    let page = 4096usize;
    let start = addr & !(page - 1);
    let Some(end) = addr.checked_add(len) else { return };
    // SAFETY: MADV_WILLNEED (3) only schedules readahead; it accesses no memory of this process.
    unsafe {
        let _ = madvise(start as *mut u8, end - start, 3);
    }
}
pub(super) fn will_need(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let page = 4096usize;
    let start = bytes.as_ptr() as usize & !(page - 1);
    let end = bytes.as_ptr() as usize + bytes.len();
    // SAFETY: advice over pages that contain the caller's live borrowed range; MADV_WILLNEED (3) never
    // changes the contents or the mapping.
    unsafe {
        let _ = madvise(start as *mut u8, end - start, 3);
    }
}
/// The calling thread's affinity mask (to restore after `pin`).
pub(super) fn current_affinity() -> Option<[usize; 16]> {
    let mut set = [0usize; 16];
    // SAFETY: initialized cpu_set_t-sized mask of the calling thread, no pointer retention.
    (unsafe { pthread_getaffinity_np(pthread_self(), std::mem::size_of_val(&set), set.as_mut_ptr()) } == 0)
        .then_some(set)
}
pub(super) fn restore_affinity(set: &[usize; 16]) {
    // SAFETY: as `pin`; a refusal leaves the thread where it is.
    unsafe {
        let _ = pthread_setaffinity_np(pthread_self(), std::mem::size_of_val(set), set.as_ptr());
    }
}
pub(super) fn pin(core: i32) {
    if core < 0 {
        return;
    }
    let mut set = [0usize; 16];
    if core as usize >= 1024 {
        return;
    }
    set[core as usize / 64] |= 1usize << (core as usize % 64);
    // Original intentionally ignores OS affinity refusal; it does not change math.
    // SAFETY: `set` is a live 128-byte cpu_set_t-sized mask for the calling thread; no pointer is retained.
    unsafe {
        let _ = pthread_setaffinity_np(pthread_self(), std::mem::size_of_val(&set), set.as_ptr());
    }
}
