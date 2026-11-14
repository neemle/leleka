//! A native Windows laptop is judged with DLL names and without systemd or memfd.

use super::{Facts, Gpu, Level, Needs, Profile, evaluate, level_of, needs};

/// The RTX 3080 laptop as `facts::probe` sees it natively on Windows (nvidia-smi.exe, Win32 memory, DLL search).
pub(super) fn windows_laptop() -> Facts {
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
    add_dirs_and_binaries(&mut facts);
    facts
}

/// The three directories on a roomy NTFS volume and every native program.
fn add_dirs_and_binaries(facts: &mut Facts) {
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
    check_present_dlls_pass(&mut facts, &profile, &needs);
    check_the_server_profile_needs_memfd(&mut facts, &needs);
}

fn check_present_dlls_pass(facts: &mut Facts, profile: &Profile, needs: &Needs) {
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
    let report = evaluate(facts, profile, needs);
    assert!(!report.failed(), "{}", report.render());
}

fn check_the_server_profile_needs_memfd(facts: &mut Facts, needs: &Needs) {
    // The server profile holds the archive in a sealed memfd: refused with the reason.
    let server = Profile::builtin("rtx5090-32g").unwrap();
    let report = evaluate(facts, &server, needs);
    assert_eq!(level_of(&report, "memfd"), Level::Fail);
    assert!(
        report
            .checks
            .iter()
            .any(|c| c.id == "expert-source" && c.level == Level::Fail)
    );
}
