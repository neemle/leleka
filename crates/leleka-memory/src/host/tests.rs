use super::*;

fn server() -> FakeProc {
    FakeProc::default()
        .with(
            "/proc/meminfo",
            "MemTotal: 127091644 kB\nMemAvailable: 20699384 kB\nSwapTotal: 65535996 kB\nSwapFree: \
65452100 kB\nShmem: 54338244 kB\n",
        )
        .with("/proc/self/status", "VmRSS: 100 kB\nVmPin: 52428800 kB\nThreads: 40\n")
        .with(
            "/proc/pressure/memory",
            "some avg10=0.00 avg60=0.01 avg300=0.00 total=1\nfull avg10=0.00 avg60=0.01 \
avg300=0.00 total=1\n",
        )
        .with("/proc/self/limits", "Max locked memory         8388608              8388608              bytes     \n")
        .with("/proc/sys/kernel/osrelease", "7.0.0-38-generic\n")
        .with("/proc/vmstat", "pswpin 10\npswpout 20\n")
        .with("/proc/self/cgroup", "0::/user.slice/user-1000.slice/session-578.scope\n")
}

#[test]
fn a_host_without_a_cgroup_limit_reports_meminfo() {
    let f = HostFacts::probe(&server());
    assert_eq!(f.effective_available(), Some(20_699_384 * 1024));
    assert_eq!(f.effective_total(), Some(127_091_644 * 1024));
    assert_eq!(f.memlock, Some((8 << 20, 8 << 20)));
    assert!(!f.wsl);
    assert_eq!((f.pswpin, f.pswpout), (Some(10), Some(20)));
    assert_eq!(f.status.vm_pin, Some(52_428_800 * 1024));
    assert!(f.cgroup.is_none() || f.cgroup.as_ref().unwrap().limit.is_none());
}

#[test]
fn the_tightest_cgroup_ancestor_bounds_what_is_available() {
    let mut p = server();
    let base = "/sys/fs/cgroup/user.slice/user-1000.slice/session-578.scope";
    p.set(&format!("{base}/memory.max"), "max\n");
    p.set(&format!("{base}/memory.current"), "1000000\n");
    // the parent slice is limited to 30 GiB with 28 GiB used and 1 GiB of inactive file pages
    let parent = "/sys/fs/cgroup/user.slice/user-1000.slice";
    p.set(&format!("{parent}/memory.max"), &format!("{}\n", 30u64 << 30));
    p.set(&format!("{parent}/memory.current"), &format!("{}\n", 28u64 << 30));
    p.set(&format!("{parent}/memory.stat"), &format!("inactive_file {}\nanon 1\n", 1u64 << 30));
    p.set("/sys/fs/cgroup/memory.max", "max\n");
    p.set("/sys/fs/cgroup/memory.current", "5\n");
    p.set(&format!("{base}/memory.events"), "low 0\nhigh 0\nmax 2\noom 0\noom_kill 0\n");
    let f = HostFacts::probe(&p);
    let cg = f.cgroup.as_ref().unwrap();
    assert_eq!(cg.limit, Some((30 << 30, parent.to_owned())));
    assert_eq!(cg.headroom, Some(3 << 30));
    assert_eq!(f.effective_available(), Some(3 << 30), "cgroup headroom is below MemAvailable");
    assert_eq!(f.effective_total(), Some(30 << 30));
    assert_eq!(cg.events.unwrap().max, 2);
    assert_eq!(cg.levels.len(), 3);
}

#[test]
fn a_v1_memory_controller_limit_is_honoured_on_a_hybrid_host() {
    let mut p = server();
    p.set("/proc/self/cgroup", "5:memory:/docker/abc\n0::/docker/abc\n");
    let base = "/sys/fs/cgroup/memory/docker/abc";
    p.set(&format!("{base}/memory.limit_in_bytes"), &format!("{}\n", 12u64 << 30));
    p.set(&format!("{base}/memory.usage_in_bytes"), &format!("{}\n", 11u64 << 30));
    p.set(&format!("{base}/memory.stat"), &format!("cache 1\ntotal_inactive_file {}\n", 512u64 << 20));
    p.set(&format!("{base}/memory.oom_control"), "oom_kill_disable 0\nunder_oom 0\noom_kill 2\n");
    p.set("/sys/fs/cgroup/memory/memory.limit_in_bytes", "9223372036854771712\n");
    p.set("/sys/fs/cgroup/memory/memory.usage_in_bytes", "123\n");
    let f = HostFacts::probe(&p);
    let cg = f.cgroup.as_ref().unwrap();
    assert_eq!(cg.limit, Some((12 << 30, base.to_owned())));
    assert_eq!(cg.headroom, Some((1u64 << 30) + (512 << 20)));
    assert_eq!(f.effective_available(), Some((1u64 << 30) + (512 << 20)));
    assert_eq!(cg.events.unwrap().oom_kill, 2);
}

#[test]
fn a_path_that_climbs_out_of_the_cgroup_root_is_not_followed() {
    let mut p = server();
    p.set("/proc/self/cgroup", "0::/../../etc\n");
    assert!(HostFacts::probe(&p).cgroup.is_none());
}

#[test]
fn wsl_is_recognised_from_the_kernel_release() {
    let mut p = server();
    p.set("/proc/sys/kernel/osrelease", "6.6.87.2-microsoft-standard-WSL2\n");
    assert!(HostFacts::probe(&p).wsl);
}

#[test]
fn unknown_telemetry_stays_unknown() {
    let f = HostFacts::probe(&FakeProc::default());
    assert_eq!(f.effective_available(), None);
    assert_eq!(f.effective_total(), None);
    assert_eq!(f.swap_free(), 0);
}
