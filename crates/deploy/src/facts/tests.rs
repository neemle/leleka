//! Unit tests of the host fact parsers: `nvidia-smi` CSV, `/proc/meminfo`, WSL and cgroup detection, filesystem type by
//! mount prefix, CUDA library lookup, the env-file format and the physical core count.

use super::*;

#[test]
fn nvidia_smi_csv_for_server_and_laptop() {
    let server = parse_nvidia_smi("0, NVIDIA GeForce RTX 5090, 595.99.02, 32607, 32105, 12.0\n");
    assert_eq!(server.len(), 1);
    assert_eq!(server[0].sm, Some(120));
    assert_eq!(server[0].driver_major(), Some(595));
    assert_eq!(server[0].vram_free_mib, 32105);
    let laptop = parse_nvidia_smi("0, NVIDIA GeForce RTX 3080 Laptop GPU, 617.42, 16384, 15234, 8.6\n");
    assert_eq!(laptop[0].sm, Some(86));
    assert_eq!(laptop[0].driver_major(), Some(617));
}

#[test]
fn missing_compute_capability_falls_back_to_the_name_table() {
    let gpus = parse_nvidia_smi("0, NVIDIA GeForce RTX 3080 Laptop GPU, 617.42, 16384, 15234\n");
    assert_eq!(gpus[0].sm, Some(86));
    let gpus = parse_nvidia_smi("0, NVIDIA GeForce RTX 5090, 595.99.02, 32607, 32105, [N/A]\n");
    assert_eq!(gpus[0].sm, Some(120));
    let gpus = parse_nvidia_smi("0, Mystery Board, 595.1, 8000, 8000, [N/A]\n");
    assert_eq!(gpus[0].sm, None);
    assert!(parse_nvidia_smi("garbage\n\n").is_empty());
}

#[test]
fn meminfo_bytes() {
    let memory = parse_meminfo(
        "MemTotal:       24447308 kB\nMemFree: 1 kB\nMemAvailable:   22000000 kB\nSwapTotal: 2097152 kB\n",
    );
    assert_eq!(memory.total, 24_447_308 * 1024);
    assert_eq!(memory.available, 22_000_000 * 1024);
    assert_eq!(memory.swap_total, 2_097_152 * 1024);
    assert_eq!(parse_meminfo("nothing"), Memory::default());
}

#[test]
fn wsl_and_cgroup_detection() {
    assert!(is_wsl("Linux version 5.15.167.4-microsoft-standard-WSL2 (root@x) (gcc)"));
    assert!(!is_wsl("Linux version 7.0.0-38-generic (buildd@lcy02) (gcc)"));
    assert_eq!(parse_cgroup_max("max\n"), None);
    assert_eq!(parse_cgroup_max("68719476736\n"), Some(68_719_476_736));
}

#[test]
fn filesystem_type_uses_the_longest_mount_prefix() {
    let mounts = "/dev/sdc / ext4 rw 0 0\nC:\\134 /mnt/c 9p rw 0 0\n/dev/sdd /mnt/c/data ext4 rw 0 0\n";
    assert_eq!(fs_type_for(mounts, Path::new("/mnt/c/Users/x")).as_deref(), Some("9p"));
    assert_eq!(fs_type_for(mounts, Path::new("/mnt/c/data/models")).as_deref(), Some("ext4"));
    assert_eq!(fs_type_for(mounts, Path::new("/home/x")).as_deref(), Some("ext4"));
    assert!(is_slow_foreign_fs("9p") && !is_slow_foreign_fs("ext4"));
}

#[test]
fn library_lookup_prefers_directories_then_ldconfig() {
    let ldconfig = "\tlibcublas.so.12 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcublas.so.12\n\tlibcublasLt.so.13 \
        (libc6,x86-64) => /usr/lib/libcublasLt.so.13\n";
    assert_eq!(
        find_library("libcublas.so.12", &[], ldconfig),
        Some(PathBuf::from("/usr/lib/x86_64-linux-gnu/libcublas.so.12"))
    );
    assert_eq!(find_library("libcublasLt.so.12", &[], ldconfig), None);
}

#[test]
fn env_file_parser_handles_comments_and_quotes() {
    let env = parse_env_file("# c\nA=1\n B = \"two words\" \nbad key=3\nexport X=1\nLD_LIBRARY_PATH=/a:/b\n");
    assert_eq!(env.get("A").map(String::as_str), Some("1"));
    assert_eq!(env.get("B").map(String::as_str), Some("two words"));
    assert_eq!(env.get("LD_LIBRARY_PATH").map(String::as_str), Some("/a:/b"));
    assert!(!env.contains_key("bad key"));
    assert!(!env.contains_key("export X"));
}

/// The `/proc/cpuinfo` block of one logical CPU of an 8-core package with two threads a core.
fn smt(cpu: u32, core: u32) -> String {
    format!(
        "processor	: {cpu}
physical id	: 0
core id		: {core}
cpu cores	: 8

"
    )
}

#[test]
fn physical_cores_count_each_package_and_core_pair_once() {
    let laptop: String = (0..16).map(|cpu| smt(cpu, cpu / 2)).collect();
    assert_eq!(count_physical_cores(&laptop), 8, "8 cores, 2 threads each (the i9-11900H under WSL2)");
    let two_packages = "physical id	: 0
core id	: 0

physical id	: 1
core id	: 0
";
    assert_eq!(count_physical_cores(two_packages), 2, "the same core id in two packages is two cores");
    assert_eq!(count_physical_cores("core id	: 3"), 1, "no trailing blank line, no package id");
    assert_eq!(
        count_physical_cores(
            "processor	: 0
model name	: x

"
        ),
        0,
        "no core ids: unknown"
    );
    assert_eq!(count_physical_cores(""), 0);
}
