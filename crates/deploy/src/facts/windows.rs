//! Windows probe of the host facts: nvidia-smi, memory, ports and the CUDA libraries on PATH.

use super::{
    DirFact, Facts, Path, PathBuf, ProbeRequest, WINDOWS_LIBRARIES, WINDOWS_NVIDIA_SMI_DIRS, find_in_dirs,
    parse_meminfo, parse_nvidia_smi,
};
use leleka_memory::ProcSource;
use leleka_memory_os::HostProc;
use std::{net::TcpListener, process::Command};

fn nvidia_smi() -> Option<PathBuf> {
    let path = crate::env_settings::search_path().unwrap_or_default();
    let mut dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
    dirs.extend(WINDOWS_NVIDIA_SMI_DIRS.iter().map(PathBuf::from));
    find_in_dirs("nvidia-smi.exe", &dirs)
}

fn query(smi: &Path, columns: &str) -> std::io::Result<std::process::Output> {
    Command::new(smi)
        .args([
            &format!("--query-gpu={columns}"),
            "--format=csv,noheader,nounits",
        ])
        .output()
}

pub fn probe(request: &ProbeRequest) -> Facts {
    let mut facts = Facts {
        os: "windows".to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        hf_token_set: crate::env_settings::hf_token_set(),
        ..Facts::default()
    };
    // The memory governor's Win32 view, rendered as /proc/meminfo: available = available physical memory,
    // swap = commit limit - RAM (`leleka-memory/src/winproc.rs`).
    facts.memory = HostProc::default()
        .read("/proc/meminfo")
        .map(|text| parse_meminfo(&text))
        .unwrap_or_default();
    facts.cpu_cores = std::thread::available_parallelism().map_or(0, |n| n.get() as u32);
    facts.cpu_physical_cores = crate::winsys::physical_cores().unwrap_or(0);

    probe_nvidia_smi(&mut facts);
    probe_libraries(&mut facts, request);

    probe_dirs(&mut facts, request);
    probe_ports(&mut facts, request);
    probe_binaries(&mut facts, request);
    facts
}

fn probe_nvidia_smi(facts: &mut Facts) {
    match nvidia_smi() {
        None => {
            facts.nvidia_smi_error = Some("nvidia-smi.exe was not found in PATH or System32".into())
        }
        Some(smi) => {
            facts.nvidia_smi_found = true;
            query_gpus(facts, &smi);
        }
    }
}

fn query_gpus(facts: &mut Facts, smi: &Path) {
    let first = query(
        smi,
        "index,name,driver_version,memory.total,memory.free,compute_cap",
    );
    match first {
        Ok(output) if output.status.success() => {
            facts.gpus = parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout));
        }
        Ok(output) => match query(smi, "index,name,driver_version,memory.total,memory.free") {
            Ok(second) if second.status.success() => {
                facts.gpus = parse_nvidia_smi(&String::from_utf8_lossy(&second.stdout));
            }
            _ => {
                let text = String::from_utf8_lossy(&output.stderr);
                facts.nvidia_smi_error = Some(
                    text.lines()
                        .next()
                        .unwrap_or("nvidia-smi failed")
                        .to_owned(),
                );
            }
        },
        Err(error) => facts.nvidia_smi_error = Some(error.to_string()),
    }
}

/// The directories the CUDA libraries are looked for in, in order, and the DLLs found there.
fn probe_libraries(facts: &mut Facts, request: &ProbeRequest) {
    let mut library_dirs: Vec<PathBuf> = request.extra_library_dirs.clone();
    if let Some(binary_dir) = &request.binary_dir {
        library_dirs.push(binary_dir.clone());
    }
    // Where `scripts/windows/fetch-cublas.ps1` puts the two cuBLAS DLLs.
    // LOCALAPPDATA is not set in every kind of terminal or service session: fall back to the profile folder.
    let local = crate::env_settings::local_app_data().or_else(|| {
        crate::env_settings::user_profile().map(|home| home.join("AppData").join("Local"))
    });
    if let Some(local) = local {
        library_dirs.push(local.join("leleka").join("cublas").join("bin"));
    }
    if let Some(paths) = crate::env_settings::search_path() {
        library_dirs.extend(std::env::split_paths(&paths).filter(|p| !p.as_os_str().is_empty()));
    }
    if let Some(root) = crate::env_settings::system_root() {
        library_dirs.push(root.join("System32"));
    }
    for (soname, dll) in WINDOWS_LIBRARIES {
        facts
            .libs
            .insert(soname.to_owned(), find_in_dirs(dll, &library_dirs));
    }
}

fn probe_dirs(facts: &mut Facts, request: &ProbeRequest) {
    for (key, path) in &request.dirs {
        facts.dirs.insert(
            key.clone(),
            DirFact {
                path: path.clone(),
                free_bytes: crate::winsys::free_bytes(path),
                fs_type: None,
            },
        );
    }
}

fn probe_ports(facts: &mut Facts, request: &ProbeRequest) {
    for port in &request.ports {
        if TcpListener::bind(("127.0.0.1", *port)).is_err() {
            facts.busy_ports.push(*port);
        }
    }
}

fn probe_binaries(facts: &mut Facts, request: &ProbeRequest) {
    if let Some(dir) = &request.binary_dir {
        for name in &request.binaries {
            facts
                .binaries
                .insert(name.clone(), dir.join(name).is_file());
        }
    }
}
