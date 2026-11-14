//! Tests of the procfs parsers: meminfo, status (pinned, locked, swap), memlock limit, PSI, cgroup files and smaps,
//! including refusal of malformed, duplicated or trailing-field input.

use super::*;

const MEMINFO: &str = "MemTotal:       127091644 kB\nMemFree:         2612464 kB\nMemAvailable:   20699384 kB\n\
Buffers:           37200 kB\n\
Cached:         73044620 kB\nSwapCached:        22052 kB\n\
SwapTotal:      65535996 kB\nSwapFree:       65452100 kB\nShmem:          54338244 kB\n\
Mlocked:            8724 kB\nUnevictable:        8724 kB\nHugePages_Total:       0\n\
Hugepagesize:       2048 kB\nHugetlb:               0 kB\n";

#[test]
fn meminfo_reads_the_5090_server_snapshot() {
    let m = parse_meminfo(MEMINFO);
    assert_eq!(m.mem_total, Some(127_091_644 * 1024));
    assert_eq!(m.mem_available, Some(20_699_384 * 1024));
    assert_eq!(m.swap_total, Some(65_535_996 * 1024));
    assert_eq!(m.shmem, Some(54_338_244 * 1024));
    assert_eq!(m.hugepages_total, Some(0));
    assert_eq!(m.hugepage_size, Some(2048 * 1024));
    assert_eq!(m.hugetlb, Some(0));
}

#[test]
fn meminfo_never_turns_a_malformed_or_duplicated_number_into_a_value() {
    for bad in [
        "MemAvailable: -1 kB\n",
        "MemAvailable: 1 MB\n",
        "MemAvailable: x kB\n",
        "MemAvailable: 18446744073709551615 kB\n",
        "MemAvailable: 1 kB extra\n",
        "MemAvailable: 1 kB\nMemAvailable: 2 kB\n",
    ] {
        assert_eq!(parse_meminfo(bad).mem_available, None, "{bad:?}");
    }
    assert_eq!(parse_meminfo("").mem_total, None);
    assert_eq!(parse_meminfo("MemAvailableX: 5 kB\n").mem_available, None);
    assert_eq!(parse_meminfo("MemAvailable:\t7\tkB\r\n").mem_available, Some(7 * 1024));
}

#[test]
fn status_reads_pinned_locked_and_swap() {
    let t = "Name:\tleleka\nVmPeak:\t 1 kB\nVmPin:\t 52428800 kB\nVmHWM:\t 70000000 kB\nVmRSS:\t 61000000 kB\n\
RssAnon:\t 1000 kB\nRssFile:\t 2000 kB\n\
RssShmem:\t 3000 kB\nVmSwap:\t 12 kB\nVmLck:\t 8 kB\nThreads:\t 41\nCapEff:\t0000000000004000\n";
    let s = parse_status(t);
    assert_eq!(s.vm_pin, Some(52_428_800 * 1024));
    assert_eq!(s.vm_rss, Some(61_000_000 * 1024));
    assert_eq!(s.vm_swap, Some(12 * 1024));
    assert_eq!(s.vm_lck, Some(8 * 1024));
    assert_eq!(s.threads, Some(41));
    assert_eq!(s.cap_eff.map(|c| c & (1 << 14) != 0), Some(true));
    assert_eq!(parse_status("VmRSS: 5 MB\n").vm_rss, None);
}

#[test]
fn memlock_limit_reads_numbers_and_unlimited() {
    let t = "Limit                     Soft Limit           Hard Limit           Units     \nMax locked \
memory         8388608              8388608              bytes     \nMax address space         unlimited            \
unlimited            bytes     \n";
    assert_eq!(parse_memlock_limit(t), Some((8 << 20, 8 << 20)));
    let u = "Max locked memory         unlimited            unlimited            bytes     \n";
    assert_eq!(parse_memlock_limit(u), Some((u64::MAX, u64::MAX)));
    assert_eq!(parse_memlock_limit("Max stack size 1 2 bytes\n"), None);
}

#[test]
fn psi_needs_both_lines_and_all_fields() {
    let t = "some avg10=0.00 avg60=0.01 avg300=0.00 total=2586497190\nfull avg10=1.50 avg60=0.01 avg300=0.00 \
total=2572226352\n";
    let p = parse_psi(t).unwrap();
    assert_eq!(p.some.total_us, 2_586_497_190);
    assert!((p.full.avg10 - 1.5).abs() < 1e-9);
    assert!(parse_psi("some avg10=0.00 avg60=0.01 avg300=0.00 total=1\n").is_none());
    assert!(parse_psi("some avg10=nan avg60=0 avg300=0 total=1\nfull avg10=0 avg60=0 avg300=0 total=1\n").is_none());
    assert!(parse_psi("some avg10=0 avg60=0 total=1\nfull avg10=0 avg60=0 avg300=0 total=1\n").is_none());
}

#[test]
fn keyed_files_reject_duplicates_and_trailing_fields() {
    assert_eq!(flat_keyed("pswpout 12\npswpin 3\n", "pswpout"), Some(12));
    assert_eq!(flat_keyed("a 1\na 2\n", "a"), None);
    assert_eq!(flat_keyed("a 1 2\n", "a"), None);
    assert_eq!(flat_keyed("a x\n", "a"), None);
    assert_eq!(flat_keyed("", "a"), None);
}

#[test]
fn cgroup_files() {
    assert_eq!(parse_cgroup_limit("max\n"), Some(None));
    assert_eq!(parse_cgroup_limit("1073741824\n"), Some(Some(1 << 30)));
    assert_eq!(parse_cgroup_limit("lots"), None);
    assert_eq!(
        parse_cgroup_path("0::/user.slice/user-1000.slice/session-578.scope\n").as_deref(),
        Some("/user.slice/user-1000.slice/session-578.scope")
    );
    assert_eq!(parse_cgroup_path("12:memory:/x\n"), None);
    assert_eq!(parse_cgroup_v1_memory_path("0::/init.scope\n5:memory:/docker/abc\n").as_deref(), Some("/docker/abc"));
    assert_eq!(parse_cgroup_v1_memory_path("5:cpu,cpuacct:/x\n0::/y\n"), None);
    let e = parse_cgroup_events("low 0\nhigh 3\nmax 4\noom 1\noom_kill 1\n").unwrap();
    assert_eq!((e.high, e.max, e.oom, e.oom_kill), (3, 4, 1, 1));
    assert!(parse_cgroup_events("low 0\nhigh 3\n").is_none());
}

#[test]
fn smaps_finds_the_memfd_mapping_with_its_swap() {
    let t = "7f0000000000-7f0100000000 r--s 00000000 00:01 4242                       /memfd:kar-archive (deleted)\n\
Size:           4194304 kB\n\
KernelPageSize:        4 kB\nRss:             4000000 kB\n\
Swap:             194304 kB\nLocked:           0 kB\n\
55e0-55e1 r-xp 00000000 08:01 1 /usr/bin/x\nSize: 4 kB\nRss: 4 kB\nSwap: 0 kB\nLocked: 0 kB\n";
    let e = parse_smaps(t);
    assert_eq!(e.len(), 2);
    assert_eq!(e[0].path, "/memfd:kar-archive (deleted)");
    assert_eq!(e[0].swap, 194_304 * 1024);
    assert_eq!(e[0].rss, 4_000_000 * 1024);
    assert_eq!(e[0].end - e[0].start, 0x1_0000_0000);
    assert_eq!(e[1].path, "/usr/bin/x");
    assert!(parse_smaps("garbage\nSwap: 1 kB\n").is_empty());
}
