//! Linux probe of the host facts: /proc, nvidia-smi, ports and the CUDA libraries in the loader path.

use super::{
    DirFact, Facts, Path, PathBuf, ProbeRequest, count_physical_cores, find_library, fs_type_for, is_wsl,
    parse_cgroup_max, parse_meminfo, parse_nvidia_smi,
};
#[cfg(target_os = "linux")]
use super::lab_holder_running;
use std::{net::TcpListener, process::Command};

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn which(name: &str, extra: &[&str]) -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .chain(extra.iter().map(PathBuf::from))
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}

fn nearest_existing(path: &Path) -> PathBuf {
    let mut current = path.to_path_buf();
    while !current.exists() {
        if !current.pop() {
            return PathBuf::from("/");
        }
    }
    current
}

fn free_bytes(path: &Path) -> Option<u64> {
    let stat = rustix::fs::statvfs(nearest_existing(path)).ok()?;
    Some(stat.f_bavail.saturating_mul(stat.f_frsize))
}

fn memfd_works() -> bool {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
    let Ok(fd) = memfd_create(
        "leleka-preflight",
        MemfdFlags::ALLOW_SEALING | MemfdFlags::CLOEXEC,
    ) else {
        return false;
    };
    fcntl_add_seals(&fd, SealFlags::SEAL).is_ok()
}

pub fn probe(request: &ProbeRequest) -> Facts {
    let mut facts = Facts {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        root: rustix::process::geteuid().is_root(),
        hf_token_set: std::env::var_os("HF_TOKEN").is_some_and(|v| !v.is_empty()),
        lab_holder: lab_holder_running(),
        ..Facts::default()
    };
    facts.wsl = is_wsl(&read("/proc/version"));
    facts.memory = parse_meminfo(&read("/proc/meminfo"));
    facts.cpu_cores = std::thread::available_parallelism().map_or(0, |n| n.get() as u32);
    facts.cpu_physical_cores = physical_cores_under_wsl(facts.wsl);
    facts.cgroup_memory_max = parse_cgroup_max(&read("/sys/fs/cgroup/memory.max"));
    facts.systemd_system = Path::new("/run/systemd/system").is_dir();
    facts.proc_fd = Path::new("/proc/self/fd").is_dir();
    facts.memfd_ok = memfd_works();

    probe_nvidia_smi(&mut facts);
    probe_libraries(&mut facts, request);

    probe_tools(&mut facts);
    probe_dirs(&mut facts, request);
    probe_ports(&mut facts, request);
    probe_binaries(&mut facts, request);
    facts
}

fn probe_nvidia_smi(facts: &mut Facts) {
    let smi = which(
        "nvidia-smi",
        &["/usr/lib/wsl/lib", "/usr/bin", "/usr/local/bin"],
    );
    match smi {
        None => {
            facts.nvidia_smi_error = Some("nvidia-smi was not found in PATH".into());
        }
        Some(smi) => {
            facts.nvidia_smi_found = true;
            query_gpus(facts, smi);
        }
    }
}

fn query_gpus(facts: &mut Facts, smi: PathBuf) {
    let output = Command::new(smi)
        .args([
            "--query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match output {
        Ok(output) if output.status.success() => {
            facts.gpus = parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout));
        }
        Ok(output) => retry_without_compute_cap(facts, &output),
        Err(error) => facts.nvidia_smi_error = Some(error.to_string()),
    }
}

/// compute_cap is unknown to old drivers: retry without it.
fn retry_without_compute_cap(facts: &mut Facts, first: &std::process::Output) {
    let retry = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match retry {
        Ok(second) if second.status.success() => {
            facts.gpus = parse_nvidia_smi(&String::from_utf8_lossy(&second.stdout));
        }
        _ => {
            let text = String::from_utf8_lossy(&first.stderr);
            facts.nvidia_smi_error = Some(
                text.lines()
                    .next()
                    .unwrap_or("nvidia-smi failed")
                    .to_owned(),
            );
        }
    }
}

fn probe_libraries(facts: &mut Facts, request: &ProbeRequest) {
    let ldconfig = Command::new("ldconfig")
        .arg("-p")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let mut library_dirs: Vec<PathBuf> = request.extra_library_dirs.clone();
    if let Some(paths) = std::env::var_os("LD_LIBRARY_PATH") {
        library_dirs.extend(std::env::split_paths(&paths).filter(|p| !p.as_os_str().is_empty()));
    }
    for fixed in [
        "/usr/lib/wsl/lib",
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
    ] {
        library_dirs.push(PathBuf::from(fixed));
    }
    for soname in ["libcuda.so.1", "libcublas.so.12", "libcublasLt.so.12"] {
        facts.libs.insert(
            soname.to_owned(),
            find_library(soname, &library_dirs, &ldconfig),
        );
    }
}

fn probe_dirs(facts: &mut Facts, request: &ProbeRequest) {
    let mounts = read("/proc/mounts");
    for (key, path) in &request.dirs {
        facts.dirs.insert(
            key.clone(),
            DirFact {
                path: path.clone(),
                free_bytes: free_bytes(path),
                fs_type: fs_type_for(&mounts, &nearest_existing(path)),
            },
        );
    }
}

fn probe_tools(facts: &mut Facts) {
    for tool in ["curl", "wget", "tar", "xz", "systemctl", "ldd"] {
        facts.tools.insert(
            tool.to_owned(),
            which(tool, &["/usr/sbin", "/sbin"]).is_some(),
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
                .insert(name.clone(), is_executable(&dir.join(name)));
        }
    }
}

fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

/// Only under WSL2 (the 8-core laptop on route A) the CPU pool's workers must not outnumber the physical cores, as on
/// native Windows; other Linux hosts keep their worker counts (the 5090 server is unchanged).
fn physical_cores_under_wsl(wsl: bool) -> u32 {
    if wsl { count_physical_cores(&read("/proc/cpuinfo")) } else { 0 }
}
