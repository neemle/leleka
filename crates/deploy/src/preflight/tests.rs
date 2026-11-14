//! Unit tests of the preflight checks: GPU and driver, host resources (RAM, disk, libraries, tools) and the Windows
//! host, each judged as pass, warn or fail with a fix, over server facts.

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
    add_libraries_tools_and_dirs(&mut facts);
    facts
}

/// The three CUDA libraries, the download and unpack tools, and the three directories with room.
fn add_libraries_tools_and_dirs(facts: &mut Facts) {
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

mod gpu_and_driver;
mod host_resources;
mod windows_host;
