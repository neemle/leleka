//! Host facts for the preflight: pure parsers (unit-tested on any OS) and a Linux probe that fills `Facts`.
//!
//! `Facts` is plain data so that `preflight::evaluate` can be tested with synthetic hosts. Nothing here creates
//! a CUDA context; the GPU is read through `nvidia-smi`.
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub driver: String,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    /// Compute capability times ten (12.0 -> 120, 8.6 -> 86).
    pub sm: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub total: u64,
    pub available: u64,
    pub swap_total: u64,
}

/// What `probe` reads about one directory the deployment will write to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirFact {
    pub path: PathBuf,
    /// Free bytes of the file system that holds (or would hold) the directory.
    pub free_bytes: Option<u64>,
    /// File system type of the mount that holds it (`ext4`, `9p`, `drvfs`, ...).
    pub fs_type: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Facts {
    pub os: String,
    pub arch: String,
    pub root: bool,
    pub nvidia_smi_found: bool,
    pub nvidia_smi_error: Option<String>,
    pub gpus: Vec<Gpu>,
    pub memory: Memory,
    /// Logical CPUs this process may use (affinity and cgroup quota aware); 0 when unknown.
    pub cpu_cores: u32,
    /// Physical cores (SMT siblings counted once) when the platform says so (Windows); 0 when unknown. The CPU expert pool's
    /// workers spin, so a worker without a core of its own slows the ones that have one (`native-cpu-expert::pool_plan`).
    pub cpu_physical_cores: u32,
    /// `memory.max` of the cgroup this process runs in, when limited.
    pub cgroup_memory_max: Option<u64>,
    pub wsl: bool,
    pub systemd_system: bool,
    pub proc_fd: bool,
    pub memfd_ok: bool,
    pub libs: BTreeMap<String, Option<PathBuf>>,
    pub tools: BTreeMap<String, bool>,
    pub dirs: BTreeMap<String, DirFact>,
    pub busy_ports: Vec<u16>,
    pub binaries: BTreeMap<String, bool>,
    pub hf_token_set: bool,
    /// The lab's KAR holder (`kar_holder*.py`, outside this repository) runs on this host: it keeps its own sealed copy of the
    /// archive (51 GB of RAM) and the GPU job queue, so a product start next to it cannot fit. Linux only.
    pub lab_holder: bool,
}

/// What `probe` must look at beyond the machine itself.
#[derive(Clone, Debug, Default)]
pub struct ProbeRequest {
    pub dirs: Vec<(String, PathBuf)>,
    pub ports: Vec<u16>,
    pub binary_dir: Option<PathBuf>,
    pub binaries: Vec<String>,
    pub extra_library_dirs: Vec<PathBuf>,
}

/// Directories where a Windows `nvidia-smi.exe` lives when it is not in `PATH`.
pub const WINDOWS_NVIDIA_SMI_DIRS: [&str; 2] = [
    "C:\\Windows\\System32",
    "C:\\Program Files\\NVIDIA Corporation\\NVSMI",
];

/// The DLL that stands for each soname the Linux preflight looks up (`facts.libs` keeps the soname keys on both OSes).
pub const WINDOWS_LIBRARIES: [(&str, &str); 3] = [
    ("libcuda.so.1", "nvcuda.dll"),
    ("libcublas.so.12", "cublas64_12.dll"),
    ("libcublasLt.so.12", "cublasLt64_12.dll"),
];

#[cfg(windows)]
mod windows {
    use super::*;
    use leleka_memory::{ProcSource, RealProc};
    use std::{net::TcpListener, process::Command};

    fn nvidia_smi() -> Option<PathBuf> {
        let path = std::env::var_os("PATH").unwrap_or_default();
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
            hf_token_set: std::env::var_os("HF_TOKEN").is_some_and(|v| !v.is_empty()),
            ..Facts::default()
        };
        // The memory governor's Win32 view, rendered as /proc/meminfo: available = available physical memory,
        // swap = commit limit - RAM (`leleka-memory/src/winproc.rs`).
        facts.memory = RealProc
            .read("/proc/meminfo")
            .map(|text| parse_meminfo(&text))
            .unwrap_or_default();
        facts.cpu_cores = std::thread::available_parallelism().map_or(0, |n| n.get() as u32);
        facts.cpu_physical_cores = crate::winsys::physical_cores().unwrap_or(0);

        match nvidia_smi() {
            None => {
                facts.nvidia_smi_error =
                    Some("nvidia-smi.exe was not found in PATH or System32".into())
            }
            Some(smi) => {
                facts.nvidia_smi_found = true;
                match query(
                    &smi,
                    "index,name,driver_version,memory.total,memory.free,compute_cap",
                ) {
                    Ok(output) if output.status.success() => {
                        facts.gpus = parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout));
                    }
                    Ok(output) => {
                        match query(&smi, "index,name,driver_version,memory.total,memory.free") {
                            Ok(second) if second.status.success() => {
                                facts.gpus =
                                    parse_nvidia_smi(&String::from_utf8_lossy(&second.stdout));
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
                        }
                    }
                    Err(error) => facts.nvidia_smi_error = Some(error.to_string()),
                }
            }
        }

        let mut library_dirs: Vec<PathBuf> = request.extra_library_dirs.clone();
        if let Some(binary_dir) = &request.binary_dir {
            library_dirs.push(binary_dir.clone());
        }
        // Where `scripts/windows/fetch-cublas.ps1` puts the two cuBLAS DLLs.
        // LOCALAPPDATA is not set in every kind of terminal or service session: fall back to the profile folder.
        let local = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .map(|home| PathBuf::from(home).join("AppData").join("Local"))
            });
        if let Some(local) = local {
            library_dirs.push(local.join("leleka").join("cublas").join("bin"));
        }
        if let Some(paths) = std::env::var_os("PATH") {
            library_dirs
                .extend(std::env::split_paths(&paths).filter(|p| !p.as_os_str().is_empty()));
        }
        if let Some(root) = std::env::var_os("SystemRoot") {
            library_dirs.push(PathBuf::from(root).join("System32"));
        }
        for (soname, dll) in WINDOWS_LIBRARIES {
            facts
                .libs
                .insert(soname.to_owned(), find_in_dirs(dll, &library_dirs));
        }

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
        for port in &request.ports {
            if TcpListener::bind(("127.0.0.1", *port)).is_err() {
                facts.busy_ports.push(*port);
            }
        }
        if let Some(dir) = &request.binary_dir {
            for name in &request.binaries {
                facts
                    .binaries
                    .insert(name.clone(), dir.join(name).is_file());
            }
        }
        facts
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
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
        facts.cgroup_memory_max = parse_cgroup_max(&read("/sys/fs/cgroup/memory.max"));
        facts.systemd_system = Path::new("/run/systemd/system").is_dir();
        facts.proc_fd = Path::new("/proc/self/fd").is_dir();
        facts.memfd_ok = memfd_works();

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
                match Command::new(smi)
                    .args([
                        "--query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap",
                        "--format=csv,noheader,nounits",
                    ])
                    .output()
                {
                    Ok(output) if output.status.success() => {
                        facts.gpus = parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout));
                    }
                    Ok(output) => {
                        // compute_cap is unknown to old drivers: retry without it.
                        let retry = Command::new("nvidia-smi")
                            .args([
                                "--query-gpu=index,name,driver_version,memory.total,memory.free",
                                "--format=csv,noheader,nounits",
                            ])
                            .output();
                        match retry {
                            Ok(second) if second.status.success() => {
                                facts.gpus =
                                    parse_nvidia_smi(&String::from_utf8_lossy(&second.stdout));
                            }
                            _ => {
                                let text = String::from_utf8_lossy(&output.stderr);
                                facts.nvidia_smi_error =
                                    Some(text.lines().next().unwrap_or("nvidia-smi failed").to_owned());
                            }
                        }
                    }
                    Err(error) => facts.nvidia_smi_error = Some(error.to_string()),
                }
            }
        }

        let ldconfig = Command::new("ldconfig")
            .arg("-p")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let mut library_dirs: Vec<PathBuf> = request.extra_library_dirs.clone();
        if let Some(paths) = std::env::var_os("LD_LIBRARY_PATH") {
            library_dirs
                .extend(std::env::split_paths(&paths).filter(|p| !p.as_os_str().is_empty()));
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

        for tool in ["curl", "wget", "tar", "xz", "systemctl", "ldd"] {
            facts.tools.insert(
                tool.to_owned(),
                which(tool, &["/usr/sbin", "/sbin"]).is_some(),
            );
        }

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
        for port in &request.ports {
            if TcpListener::bind(("127.0.0.1", *port)).is_err() {
                facts.busy_ports.push(*port);
            }
        }
        if let Some(dir) = &request.binary_dir {
            for name in &request.binaries {
                facts
                    .binaries
                    .insert(name.clone(), is_executable(&dir.join(name)));
            }
        }
        facts
    }

    fn is_executable(path: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
}

#[cfg(test)]
mod tests;

mod impl_gpu;
#[allow(unused_imports)]
pub use impl_gpu::find_in_dirs;
#[allow(unused_imports)]
pub use impl_gpu::find_library;
#[allow(unused_imports)]
pub use impl_gpu::fs_type_for;
#[allow(unused_imports)]
pub use impl_gpu::is_slow_foreign_fs;
#[allow(unused_imports)]
pub use impl_gpu::is_wsl;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use impl_gpu::lab_holder_running;
#[cfg(not(target_os = "linux"))]
#[allow(unused_imports)]
use impl_gpu::lab_holder_running;
#[allow(unused_imports)]
pub use impl_gpu::parse_cgroup_max;
#[allow(unused_imports)]
pub use impl_gpu::parse_compute_capability;
#[allow(unused_imports)]
pub use impl_gpu::parse_env_file;
#[allow(unused_imports)]
pub use impl_gpu::parse_meminfo;
#[allow(unused_imports)]
pub use impl_gpu::parse_nvidia_smi;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
pub use impl_gpu::probe;
#[cfg(windows)]
#[allow(unused_imports)]
pub use impl_gpu::probe;
#[cfg(all(not(target_os = "linux"), not(windows)))]
#[allow(unused_imports)]
pub use impl_gpu::probe;
#[allow(unused_imports)]
use impl_gpu::sm_from_name;
