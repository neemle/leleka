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
    std::fs::read_to_string(path).ok().and_then(|s| s.split_whitespace().next()?.parse().ok()).unwrap_or(-1)
}
#[cfg(unix)]
pub fn detect_cpu_topology(skip_first: bool, affinity: PoolAffinity) -> CpuTopology {
    let mut t = CpuTopology { host_core: -1, ..CpuTopology::default() };
    let mut mask = [0usize; 16];
    let mut allowed = Vec::new();
    if
    /* SAFETY: `mask` is a live, writable 128-byte cpu_set_t-sized buffer; no pointer is retained. */
    unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) } == 0 {
        for i in 0..1024 {
            if mask[i / 64] & (1usize << (i % 64)) != 0 {
                allowed.push(i as i32);
            }
        }
    } else {
        allowed.extend(0..std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0) as i32);
    }
    let mut seen = Vec::new();
    let mut all = Vec::new();
    let mut max = 0;
    let mut min = 1_000_000;
    for cpu in allowed {
        let package = number(format!("/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"));
        let core = number(format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_id"));
        let cap = number(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"));
        if cap > 0 {
            max = max.max(cap);
            min = min.min(cap);
        }
        let sibling = if package >= 0 && core >= 0 {
            let key = (package, core);
            if seen.contains(&key) {
                true
            } else {
                seen.push(key);
                false
            }
        } else {
            false
        };
        all.push((cpu, cap, sibling));
    }
    t.is_hybrid = max > 0 && max > min;
    if t.is_hybrid {
        for &(_, cap, sibling) in &all {
            if cap == max {
                if !sibling {
                    t.p_cores += 1;
                }
                t.p_threads += 1;
            } else if !sibling {
                t.e_cores += 1;
            }
        }
    } else {
        t.p_cores = seen.len();
        t.p_threads = all.len();
    }
    if affinity == PoolAffinity::All || !t.is_hybrid {
        t.worker_cores = all.iter().filter_map(|&(cpu, _, sib)| (!sib).then_some(cpu)).collect();
        if skip_first && !t.worker_cores.is_empty() {
            t.host_core = t.worker_cores.remove(0);
        }
        return t;
    }
    let mut primary = Vec::new();
    let mut siblings = Vec::new();
    let mut efficient = Vec::new();
    for (cpu, cap, sib) in all {
        if cap == max {
            if sib {
                siblings.push(cpu);
            } else {
                primary.push(cpu);
            }
        } else {
            efficient.push(cpu);
        }
    }
    if skip_first && !primary.is_empty() {
        t.host_core = primary.remove(0);
    }
    t.worker_cores = primary;
    t.worker_cores.extend(siblings);
    if affinity != PoolAffinity::PCores {
        t.worker_cores.extend(efficient);
    }
    t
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
