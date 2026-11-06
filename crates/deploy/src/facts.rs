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
mod windows;

#[cfg(target_os = "linux")]
mod linux;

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
