//! Memory, disk, ports, WSL and systemd checks.

use super::{Facts, GIB, Gpu, Level, Memory, Profile, evaluate, level_of, needs, server_facts};

fn wsl_laptop_with_12_gib() -> Facts {
    let mut facts = server_facts();
    facts.wsl = true;
    facts.gpus[0] = Gpu {
        index: 0,
        name: "NVIDIA GeForce RTX 3080 Laptop GPU".into(),
        driver: "617.42".into(),
        vram_total_mib: 16384,
        vram_free_mib: 15234,
        sm: Some(86),
    };
    facts.memory = Memory {
        total: 12 * GIB,
        available: 9 * GIB,
        swap_total: 0,
    };
    facts
}

#[test]
fn laptop_under_default_wsl_memory_gets_wslconfig_advice() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    let mut facts = wsl_laptop_with_12_gib();
    let mut n = needs();
    n.binary_has_sm86 = Some(true);
    let report = evaluate(&facts, &profile, &n);
    assert_eq!(level_of(&report, "ram"), Level::Fail);
    let text = report.render();
    assert!(
        text.contains(".wslconfig")
            && text.contains("memory=32GB")
            && text.contains("wsl --shutdown"),
        "{text}"
    );
    assert_eq!(level_of(&report, "arch"), Level::Pass);
    // 24 GB as WSL2 gives by default passes.
    facts.memory = Memory {
        total: 24_447_308 * 1024,
        available: 22 * GIB,
        swap_total: 0,
    };
    let report = evaluate(&facts, &profile, &n);
    assert!(!report.failed(), "{}", report.render());
}

#[test]
fn model_volume_on_a_windows_mount_is_refused_under_wsl() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    let mut facts = server_facts();
    facts.wsl = true;
    facts.dirs.get_mut("assets").unwrap().fs_type = Some("9p".into());
    let report = evaluate(&facts, &profile, &needs());
    assert_eq!(level_of(&report, "wsl"), Level::Fail);
    assert!(report.render().contains("/mnt/c"));
}

#[test]
fn low_disk_reports_the_volume_before_anything_is_downloaded() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.dirs.get_mut("assets").unwrap().free_bytes = Some(53 * GIB);
    let report = evaluate(&facts, &profile, &needs());
    assert_eq!(level_of(&report, "disk"), Level::Fail);
    let text = report.render();
    assert!(
        text.contains("assets /data/assets: 53.0 GiB free"),
        "{text}"
    );
    assert!(text.contains("Nothing was downloaded yet"), "{text}");
    // With the model already present the same volume is fine.
    let mut n = needs();
    n.shard_bytes_missing = 0;
    n.kar_bytes_missing = 0;
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "disk"),
        Level::Pass
    );
}

#[test]
fn memory_is_judged_by_the_profile_kar_source() {
    let server = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.memory = Memory {
        total: 64 * GIB,
        available: 40 * GIB,
        swap_total: 0,
    };
    let report = evaluate(&facts, &server, &needs());
    assert_eq!(level_of(&report, "ram"), Level::Fail);
    assert!(
        report
            .render()
            .contains("sealed archive copy needs the whole archive in RAM")
    );
    facts.memory = Memory {
        total: 128 * GIB,
        available: 100 * GIB,
        swap_total: 0,
    };
    facts.cgroup_memory_max = Some(32 * GIB);
    assert_eq!(
        level_of(&evaluate(&facts, &server, &needs()), "ram"),
        Level::Fail
    );
}

#[test]
fn an_inherited_sealed_archive_is_not_counted_twice() {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    // the full 55 GB copy; the shipped `ple_only` form needs about 39 GB less
    profile.memfd_extents = crate::profile::MemfdExtents::Full;
    let mut facts = server_facts();
    // 70 GiB available: not enough to copy the archive and hold the 50 GB expert bank, enough when the
    // parent already holds the sealed archive.
    facts.memory = Memory {
        total: 121 * GIB,
        available: 70 * GIB,
        swap_total: 0,
    };
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &needs()), "ram"),
        Level::Fail
    );
    let mut n = needs();
    n.kar_fd_inherited = true;
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "ram"),
        Level::Pass
    );
    facts.memory.available = 20 * GIB;
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "ram"),
        Level::Fail
    );
}

#[test]
fn a_running_service_owns_its_ports_and_a_stranger_does_not() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.busy_ports = vec![8081];
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &needs()), "ports"),
        Level::Fail
    );
    let mut n = needs();
    n.service_running = true;
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "ports"),
        Level::Pass
    );
}

#[test]
fn other_platforms_stop_at_the_first_check() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let facts = Facts {
        os: "macos".into(),
        arch: "aarch64".into(),
        ..Facts::default()
    };
    let report = evaluate(&facts, &profile, &needs());
    assert!(report.failed());
    assert_eq!(report.checks.len(), 1);
}

#[test]
fn no_systemd_points_at_foreground_mode() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.systemd_system = false;
    facts.wsl = true;
    let report = evaluate(&facts, &profile, &needs());
    assert_eq!(level_of(&report, "systemd"), Level::Fail);
    assert!(report.render().contains("--foreground"));
    let mut n = needs();
    n.wants_systemd = false;
    assert!(
        !evaluate(&facts, &profile, &n)
            .checks
            .iter()
            .any(|c| c.id == "systemd")
    );
}
