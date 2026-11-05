//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::facts::{DirFact, Memory};

fn server_facts() -> Facts {
    let mut facts = Facts {
        os: "linux".into(),
        arch: "x86_64".into(),
        nvidia_smi_found: true,
        gpus: vec![Gpu {
            index: 0,
            name: "NVIDIA GeForce RTX 5090".into(),
            driver: "595.99.02".into(),
            vram_total_mib: 32607,
            vram_free_mib: 32105,
            sm: Some(120),
        }],
        memory: Memory {
            total: 121 * GIB,
            available: 118 * GIB,
            swap_total: 0,
        },
        systemd_system: true,
        proc_fd: true,
        memfd_ok: true,
        ..Facts::default()
    };
    facts.libs.insert(
        "libcublas.so.12".into(),
        Some("/opt/c/libcublas.so.12".into()),
    );
    facts.libs.insert(
        "libcublasLt.so.12".into(),
        Some("/opt/c/libcublasLt.so.12".into()),
    );
    facts.libs.insert(
        "libcuda.so.1".into(),
        Some("/usr/lib/x86_64-linux-gnu/libcuda.so.1".into()),
    );
    for tool in ["curl", "tar", "xz", "systemctl"] {
        facts.tools.insert(tool.into(), true);
    }
    for key in ["assets", "state", "prefix"] {
        facts.dirs.insert(
            key.into(),
            DirFact {
                path: format!("/data/{key}").into(),
                free_bytes: Some(900 * GIB),
                fs_type: Some("ext4".into()),
            },
        );
    }
    facts
}

fn needs() -> Needs {
    Needs {
        assets_dir: "/data/assets".into(),
        shard_bytes_missing: 83_617_662_656,
        kar_bytes_missing: ARCHIVE_BYTES * 12 / 10,
        install_binaries: true,
        may_install_cublas: true,
        cublas_download_bytes: 500 << 20,
        wants_systemd: true,
        service_ports: vec![("api".into(), 8081), ("engine".into(), 18766)],
        ..Needs::default()
    }
}

fn level_of(report: &Report, id: &str) -> Level {
    report
        .checks
        .iter()
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("no check {id}"))
        .level
}

#[test]
fn the_expert_tier_is_always_reported_on_or_off() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let report_for = |state: Option<ExpertProfileState>| {
        let mut n = needs();
        n.expert_profile = state;
        evaluate(&server_facts(), &profile, &n)
    };
    let report = report_for(Some(ExpertProfileState::Valid));
    assert_eq!(level_of(&report, "expert-profile"), Level::Pass);
    assert!(
        report.render().contains("ON:") && report.render().contains("8f59b4aa...388975baf")
    );
    for (state, needle) in [
        (ExpertProfileState::Absent, "OFF until installed"),
        (
            ExpertProfileState::WrongDigest,
            "does not have the pinned sha256",
        ),
        (ExpertProfileState::OptedOut, "--no-expert-tier was given"),
    ] {
        let report = report_for(Some(state));
        assert_eq!(level_of(&report, "expert-profile"), Level::Warn);
        let text = report.render();
        assert!(text.contains("OFF") && text.contains(needle), "{text}");
    }
    // an absent table names the way out
    assert!(
        report_for(Some(ExpertProfileState::Absent))
            .render()
            .contains("--expert-profile-file")
    );
}

#[test]
fn healthy_server_passes_everything() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let report = evaluate(&server_facts(), &profile, &needs());
    assert!(!report.failed(), "{}", report.render());
    assert_eq!(level_of(&report, "arch"), Level::Pass);
    assert_eq!(level_of(&report, "memfd"), Level::Pass);
}

#[test]
fn old_driver_and_busy_gpu_fail_with_actionable_text() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.gpus[0].driver = "580.65.06".into();
    facts.gpus[0].vram_free_mib = 9000;
    let report = evaluate(&facts, &profile, &needs());
    assert_eq!(level_of(&report, "driver"), Level::Fail);
    assert_eq!(level_of(&report, "vram"), Level::Fail);
    let text = report.render();
    assert!(text.contains("580.65.06 is older than 595"), "{text}");
    assert!(text.contains("--gpu-budget-gib"), "{text}");
}

#[test]
fn a_running_lab_holder_is_named_as_the_reason_the_gpu_is_taken() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.gpus[0].vram_free_mib = 1200;
    facts.lab_holder = true;
    let text = evaluate(&facts, &profile, &needs()).render();
    assert!(
        text.contains("kar_holder") && text.contains("Lab mode"),
        "{text}"
    );
    facts.lab_holder = false;
    let text = evaluate(&facts, &profile, &needs()).render();
    assert!(
        !text.contains("kar_holder") && text.contains("--gpu-budget-gib"),
        "{text}"
    );
}

#[test]
fn no_gpu_names_the_wsl_remedy_under_wsl() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    let mut facts = server_facts();
    facts.gpus.clear();
    facts.nvidia_smi_found = false;
    facts.wsl = true;
    let report = evaluate(&facts, &profile, &needs());
    assert_eq!(level_of(&report, "gpu"), Level::Fail);
    assert!(report.render().contains("Windows driver"));
}

#[test]
fn laptop_under_default_wsl_memory_gets_wslconfig_advice() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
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
fn sm86_card_needs_binaries_with_the_companion_feature() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    let mut facts = server_facts();
    facts.gpus[0].sm = Some(86);
    facts.gpus[0].vram_total_mib = 16384;
    facts.gpus[0].vram_free_mib = 15000;
    let mut n = needs();
    n.binary_has_sm86 = Some(false);
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "arch"),
        Level::Fail
    );
    n.binary_has_sm86 = None;
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &n), "arch"),
        Level::Warn
    );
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
fn missing_cublas_is_fixable_unless_the_tools_are_missing_too() {
    let profile = Profile::builtin("rtx5090-32g").unwrap();
    let mut facts = server_facts();
    facts.libs.insert("libcublas.so.12".into(), None);
    facts.libs.insert("libcublasLt.so.12".into(), None);
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &needs()), "cublas"),
        Level::Warn
    );
    facts.tools.insert("xz".into(), false);
    assert_eq!(
        level_of(&evaluate(&facts, &profile, &needs()), "cublas"),
        Level::Fail
    );
    let mut n = needs();
    n.may_install_cublas = false;
    facts.tools.insert("xz".into(), true);
    let report = evaluate(&facts, &profile, &n);
    assert_eq!(level_of(&report, "cublas"), Level::Fail);
    assert!(report.render().contains("--cublas-dir"));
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
    profile.memfd_extents = crate::profile::MemfdExtents::Full; // the full 55 GB copy; the shipped `ple_only` form needs about 39 GB less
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

/// The RTX 3080 laptop as `facts::probe` sees it natively on Windows (nvidia-smi.exe, Win32 memory, DLL search).
fn windows_laptop() -> Facts {
    let mut facts = Facts {
        os: "windows".into(),
        arch: "x86_64".into(),
        gpus: vec![Gpu {
            index: 0,
            name: "NVIDIA GeForce RTX 3080 Laptop GPU".into(),
            driver: "617.42".into(),
            vram_total_mib: 16384,
            vram_free_mib: 15234,
            sm: Some(86),
        }],
        memory: crate::facts::Memory {
            total: 48 << 30,
            available: 30 << 30,
            swap_total: 8 << 30,
        },
        cpu_cores: 16,
        nvidia_smi_found: true,
        ..Facts::default()
    };
    for key in ["assets", "state", "prefix"] {
        facts.dirs.insert(
            key.into(),
            crate::facts::DirFact {
                path: format!("C:/{key}").into(),
                free_bytes: Some(1 << 40),
                fs_type: None,
            },
        );
    }
    for name in crate::layout::BINARIES {
        facts.binaries.insert(name.into(), true);
    }
    facts
}

#[test]
fn a_windows_laptop_is_judged_natively_with_dll_names_and_no_systemd_or_memfd() {
    let profile = Profile::builtin("rtx3080-16g").unwrap();
    let mut facts = windows_laptop();
    let mut needs = needs();
    needs.binary_has_sm86 = Some(true);
    needs.may_install_cublas = false;
    (
        needs.wants_systemd,
        needs.shard_bytes_missing,
        needs.kar_bytes_missing,
    ) = (false, 0, 0);
    // cuBLAS DLLs missing: a failure that names the DLLs and the remedy, never a download of the Linux tarball.
    let report = evaluate(&facts, &profile, &needs);
    let cublas = report.checks.iter().find(|c| c.id == "cublas").unwrap();
    assert_eq!(cublas.level, Level::Fail);
    assert!(
        cublas.detail.contains("cublas64_12.dll")
            && cublas.fix.as_deref().unwrap().contains("--cublas-dir"),
        "{cublas:?}"
    );
    assert_eq!(level_of(&report, "platform"), Level::Pass);
    assert_eq!(level_of(&report, "gpu"), Level::Pass);
    assert_eq!(level_of(&report, "memfd"), Level::Pass);
    facts.libs.insert(
        "libcublas.so.12".into(),
        Some("C:/cuda/cublas64_12.dll".into()),
    );
    facts.libs.insert(
        "libcublasLt.so.12".into(),
        Some("C:/cuda/cublasLt64_12.dll".into()),
    );
    facts.libs.insert(
        "libcuda.so.1".into(),
        Some("C:/Windows/System32/nvcuda.dll".into()),
    );
    let report = evaluate(&facts, &profile, &needs);
    assert!(!report.failed(), "{}", report.render());
    // The server profile holds the archive in a sealed memfd: refused with the reason.
    let server = Profile::builtin("rtx5090-32g").unwrap();
    let report = evaluate(&facts, &server, &needs);
    assert_eq!(level_of(&report, "memfd"), Level::Fail);
    assert!(
        report
            .checks
            .iter()
            .any(|c| c.id == "expert-source" && c.level == Level::Fail)
    );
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
