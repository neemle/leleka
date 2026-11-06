//! Literal Original Linux hybrid topology and reversible host affinity.
use super::rust_platform::pin;
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PoolAffinity {
    Auto,
    PCores,
    #[default]
    All,
}
#[derive(Clone, Debug, Default)]
pub struct CpuTopology {
    pub is_hybrid: bool,
    pub p_cores: usize,
    pub p_threads: usize,
    pub e_cores: usize,
    pub worker_cores: Vec<i32>,
    pub host_core: i32,
}
#[cfg(unix)]
unsafe extern "C" {
    fn sched_getaffinity(pid: i32, bytes: usize, set: *mut usize) -> i32;
    fn pthread_getaffinity_np(thread: usize, bytes: usize, set: *mut usize) -> i32;
    fn pthread_setaffinity_np(thread: usize, bytes: usize, set: *const usize) -> i32;
    fn pthread_self() -> usize;
}
#[cfg(unix)]
fn number(path: String) -> i64 {
    std::fs::read_to_string(path).map_or(-1, |text| super::rust_platform::parse_leading_number(&text))
}
/// What sysfs says about one logical CPU (-1 where a file is missing or has no number).
#[cfg(unix)]
#[derive(Clone, Copy)]
struct CpuInfo {
    cpu: i32,
    package: i64,
    core: i64,
    capacity: i64,
}
#[cfg(unix)]
fn read_cpu_info(cpu: i32) -> CpuInfo {
    let package = number(format!("/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"));
    let core = number(format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_id"));
    let capacity = number(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"));
    CpuInfo { cpu, package, core, capacity }
}
/// The logical CPUs this process may run on: its affinity mask, else every CPU `available_parallelism` counts.
#[cfg(unix)]
fn allowed_cpus() -> Vec<i32> {
    let mut mask = [0usize; 16];
    if
    /* SAFETY: `mask` is a live, writable 128-byte cpu_set_t-sized buffer; no pointer is retained. */
    unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) } == 0 {
        return super::rust_platform::mask_cpus(&mask);
    }
    (0..std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0) as i32).collect()
}
/// The CPUs in the order read, each with its capacity and whether an earlier CPU already has its (package, core) ids
/// (an SMT sibling); the highest and lowest nonzero capacity; the number of distinct cores.
#[cfg(unix)]
struct Scan {
    rows: Vec<(i32, i64, bool)>,
    cores: usize,
    max: i64,
    min: i64,
}
/// True when `info` has the (package, core) ids of an earlier CPU; else the pair is recorded in `seen`.
#[cfg(unix)]
fn record_core(seen: &mut Vec<(i64, i64)>, info: &CpuInfo) -> bool {
    if info.package < 0 || info.core < 0 {
        return false;
    }
    let key = (info.package, info.core);
    if seen.contains(&key) {
        return true;
    }
    seen.push(key);
    false
}
#[cfg(unix)]
fn scan_cpus(infos: &[CpuInfo]) -> Scan {
    let mut seen = Vec::new();
    let mut rows = Vec::new();
    let mut max = 0;
    let mut min = 1_000_000;
    for info in infos {
        if info.capacity > 0 {
            max = max.max(info.capacity);
            min = min.min(info.capacity);
        }
        let sibling = record_core(&mut seen, info);
        rows.push((info.cpu, info.capacity, sibling));
    }
    Scan { rows, cores: seen.len(), max, min }
}
/// Performance cores, performance threads and efficiency cores: by capacity on a hybrid CPU, else the plain counts.
#[cfg(unix)]
fn count_cores(scan: &Scan, is_hybrid: bool) -> (usize, usize, usize) {
    if !is_hybrid {
        return (scan.cores, scan.rows.len(), 0);
    }
    let (mut p_cores, mut p_threads, mut e_cores) = (0, 0, 0);
    for &(_, cap, sibling) in &scan.rows {
        if cap == scan.max {
            if !sibling {
                p_cores += 1;
            }
            p_threads += 1;
        } else if !sibling {
            e_cores += 1;
        }
    }
    (p_cores, p_threads, e_cores)
}
/// The host core (the first worker core when `skip_first`, else -1) and the worker cores: one thread per core.
#[cfg(unix)]
fn plain_cores(scan: &Scan, skip_first: bool) -> (i32, Vec<i32>) {
    let mut workers: Vec<i32> = scan.rows.iter().filter_map(|&(cpu, _, sib)| (!sib).then_some(cpu)).collect();
    let host = if skip_first && !workers.is_empty() { workers.remove(0) } else { -1 };
    (host, workers)
}
/// The host core and the worker cores of a hybrid CPU: the performance cores, then their siblings, then (unless
/// `PCores`) the efficiency cores.
#[cfg(unix)]
fn hybrid_cores(scan: &Scan, skip_first: bool, affinity: PoolAffinity) -> (i32, Vec<i32>) {
    let mut primary = Vec::new();
    let mut siblings = Vec::new();
    let mut efficient = Vec::new();
    for &(cpu, cap, sib) in &scan.rows {
        if cap != scan.max {
            efficient.push(cpu);
        } else if sib {
            siblings.push(cpu);
        } else {
            primary.push(cpu);
        }
    }
    let host = if skip_first && !primary.is_empty() { primary.remove(0) } else { -1 };
    let mut workers = primary;
    workers.extend(siblings);
    if affinity != PoolAffinity::PCores {
        workers.extend(efficient);
    }
    (host, workers)
}
/// The topology the sysfs descriptions `infos` of the allowed CPUs give.
#[cfg(unix)]
fn topology_from(infos: &[CpuInfo], skip_first: bool, affinity: PoolAffinity) -> CpuTopology {
    let scan = scan_cpus(infos);
    let is_hybrid = scan.max > 0 && scan.max > scan.min;
    let (p_cores, p_threads, e_cores) = count_cores(&scan, is_hybrid);
    let (host_core, worker_cores) = if affinity == PoolAffinity::All || !is_hybrid {
        plain_cores(&scan, skip_first)
    } else {
        hybrid_cores(&scan, skip_first, affinity)
    };
    CpuTopology { is_hybrid, p_cores, p_threads, e_cores, worker_cores, host_core }
}
#[cfg(unix)]
pub fn detect_cpu_topology(skip_first: bool, affinity: PoolAffinity) -> CpuTopology {
    let infos: Vec<CpuInfo> = allowed_cpus().into_iter().map(read_cpu_info).collect();
    topology_from(&infos, skip_first, affinity)
}
#[cfg(unix)]
pub fn pin_current_thread(core: i32) -> i64 {
    if core < 0 {
        return -1;
    }
    let mut old = [0usize; 16];
    if
    /* SAFETY: `old` is a live 128-byte cpu_set_t-sized buffer for the calling thread. */
    unsafe { pthread_getaffinity_np(pthread_self(), std::mem::size_of_val(&old), old.as_mut_ptr()) } != 0 {
        return -1;
    }
    let previous = old[0] as i64;
    pin(core);
    previous
}
#[cfg(unix)]
pub fn restore_thread_affinity(previous: i64) {
    if previous <= 0 {
        return;
    }
    let mut mask = [0usize; 16];
    mask[0] = previous as usize; /* SAFETY: `mask` is a live 128-byte mask; a refusal leaves the thread where it is. */
    unsafe {
        let _ = pthread_setaffinity_np(pthread_self(), std::mem::size_of_val(&mask), mask.as_ptr());
    }
}

/// Windows: the machine is treated as non-hybrid (every physical core is a worker core, SMT siblings are skipped), the
/// non-hybrid branch of the Linux detection. Efficiency classes of hybrid CPUs are not read.
#[cfg(windows)]
pub fn detect_cpu_topology(skip_first: bool, affinity: PoolAffinity) -> CpuTopology {
    let _ = affinity;
    let mut t = CpuTopology { host_core: -1, ..CpuTopology::default() };
    let masks = super::rust_platform::physical_core_masks();
    let all_threads: usize = masks.iter().map(|m| m.count_ones() as usize).sum();
    t.p_cores = masks.len();
    t.p_threads = all_threads;
    t.worker_cores = super::rust_platform::cores(false);
    if skip_first && !t.worker_cores.is_empty() {
        t.host_core = t.worker_cores.remove(0);
    }
    t
}
/// Pins the calling thread to `core` and returns the previous mask (word 0), or -1.
#[cfg(windows)]
pub fn pin_current_thread(core: i32) -> i64 {
    if core < 0 {
        return -1;
    }
    let Some(old) = super::rust_platform::current_affinity() else { return -1 };
    pin(core);
    old[0] as i64
}
#[cfg(windows)]
pub fn restore_thread_affinity(previous: i64) {
    if previous <= 0 {
        return;
    }
    let mut mask = [0usize; 16];
    mask[0] = previous as usize;
    super::rust_platform::restore_affinity(&mask);
}
