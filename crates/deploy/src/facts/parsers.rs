//! Parsers of what the host tools print (nvidia-smi, meminfo, mounts, loader) and the Gpu and Facts accessors.

use super::{BTreeMap, Facts, Gpu, Memory, Path, PathBuf, ProbeRequest};
#[cfg(target_os = "linux")]
use super::linux;
#[cfg(windows)]
use super::windows;

impl Gpu {
    pub fn driver_major(&self) -> Option<u32> {
        self.driver.split('.').next()?.parse().ok()
    }
}

impl Facts {
    pub fn lib(&self, soname: &str) -> Option<&PathBuf> {
        self.libs.get(soname).and_then(Option::as_ref)
    }
    pub fn tool(&self, name: &str) -> bool {
        self.tools.get(name).copied().unwrap_or(false)
    }
}

/// `nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap
/// --format=csv,noheader,nounits`. A missing or "[N/A]" compute capability falls back to a name table so older drivers
/// still classify.
pub fn parse_nvidia_smi(csv: &str) -> Vec<Gpu> {
    csv.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() < 5 {
                return None;
            }
            let index = fields[0].parse().ok()?;
            let name = fields[1].to_owned();
            let sm = fields
                .get(5)
                .and_then(|cc| parse_compute_capability(cc))
                .or_else(|| sm_from_name(&name));
            Some(Gpu {
                index,
                driver: fields[2].to_owned(),
                vram_total_mib: fields[3].parse().ok()?,
                vram_free_mib: fields[4].parse().ok()?,
                name,
                sm,
            })
        })
        .collect()
}

pub fn parse_compute_capability(text: &str) -> Option<u32> {
    let (major, minor) = text.trim().split_once('.')?;
    let (major, minor): (u32, u32) = (major.parse().ok()?, minor.parse().ok()?);
    (minor < 10).then_some(major * 10 + minor)
}

pub(super) fn sm_from_name(name: &str) -> Option<u32> {
    const TABLE: [(&str, u32); 8] = [
        ("RTX 50", 120),
        ("RTX 40", 89),
        ("RTX 3090", 86),
        ("RTX 30", 86),
        ("RTX 20", 75),
        ("A100", 80),
        ("H100", 90),
        ("L40", 89),
    ];
    TABLE
        .iter()
        .find(|(needle, _)| name.contains(needle))
        .map(|(_, sm)| *sm)
}

/// `/proc/meminfo` in bytes. `MemAvailable` is required; a kernel without it yields zeros (the caller fails closed).
pub fn parse_meminfo(text: &str) -> Memory {
    let value = |key: &str| -> u64 {
        text.lines()
            .find_map(|line| line.strip_prefix(key)?.strip_prefix(':'))
            .and_then(|rest| rest.split_whitespace().next()?.parse::<u64>().ok())
            .map_or(0, |kib| kib.saturating_mul(1024))
    };
    Memory {
        total: value("MemTotal"),
        available: value("MemAvailable"),
        swap_total: value("SwapTotal"),
    }
}

/// WSL2 identifies itself in the kernel version string (`...-microsoft-standard-WSL2`).
pub fn is_wsl(proc_version: &str) -> bool {
    let lower = proc_version.to_ascii_lowercase();
    lower.contains("microsoft") || lower.contains("wsl")
}

/// Physical cores of `/proc/cpuinfo`: the distinct (`physical id`, `core id`) pairs, so SMT siblings count once; 0 when
/// the file carries no core ids (some virtual machines and non-x86 kernels).
pub fn count_physical_cores(cpuinfo: &str) -> u32 {
    let mut pairs = std::collections::BTreeSet::new();
    let (mut package, mut core) = (None::<&str>, None::<&str>);
    for line in cpuinfo.lines().chain(std::iter::once("")) {
        match line.split_once(':') {
            Some((key, value)) if key.trim() == "physical id" => package = Some(value.trim()),
            Some((key, value)) if key.trim() == "core id" => core = Some(value.trim()),
            None if line.trim().is_empty() => {
                if let Some(core) = core.take() {
                    pairs.insert((package.unwrap_or("0"), core));
                }
            }
            _ => {}
        }
    }
    pairs.len() as u32
}

/// `memory.max` content: a byte count, or `max` for unlimited.
pub fn parse_cgroup_max(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// File system type of the longest mount point that contains `path` (`/proc/mounts` format).
pub fn fs_type_for(mounts: &str, path: &Path) -> Option<String> {
    let mut best: Option<(usize, String)> = None;
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let (Some(_device), Some(mount), Some(kind)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let mount = mount.replace("\\040", " ");
        let mount_path = Path::new(&mount);
        if path.starts_with(mount_path) && best.as_ref().is_none_or(|(len, _)| mount.len() >= *len)
        {
            best = Some((mount.len(), kind.to_owned()));
        }
    }
    best.map(|(_, kind)| kind)
}

/// File system types that are a Windows drive or a network share seen from WSL: far too slow for mapped reads.
pub fn is_slow_foreign_fs(kind: &str) -> bool {
    matches!(
        kind,
        "9p" | "drvfs" | "virtiofs" | "cifs" | "smb3" | "nfs" | "nfs4" | "fuse.sshfs"
    )
}

/// First directory in `dirs` that holds a file called `soname`, or the `ldconfig -p` entry for it.
pub fn find_library(soname: &str, dirs: &[PathBuf], ldconfig: &str) -> Option<PathBuf> {
    for dir in dirs {
        let candidate = dir.join(soname);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    ldconfig.lines().find_map(|line| {
        let line = line.trim();
        let (name, rest) = line.split_once(" (")?;
        if name.trim() != soname {
            return None;
        }
        let path = rest.split_once("=>")?.1.trim();
        Some(PathBuf::from(path))
    })
}

/// Parse `KEY=VALUE` lines of an environment file (systemd `EnvironmentFile` subset: no export, `#` comments).
pub fn parse_env_file(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                return None;
            }
            let (key, value) = line.split_once('=')?;
            let key = key.trim();
            if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return None;
            }
            let value = value.trim();
            let value = value
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .unwrap_or(value);
            Some((key.to_owned(), value.to_owned()))
        })
        .collect()
}

#[cfg(target_os = "linux")]
pub fn probe(request: &ProbeRequest) -> Facts {
    linux::probe(request)
}

#[cfg(windows)]
pub fn probe(request: &ProbeRequest) -> Facts {
    windows::probe(request)
}

#[cfg(all(not(target_os = "linux"), not(windows)))]
pub fn probe(_request: &ProbeRequest) -> Facts {
    Facts {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        ..Facts::default()
    }
}

/// The first directory of `dirs` that holds a file called `name`.
pub fn find_in_dirs(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    dirs.iter()
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}

/// Is a process whose command line names `kar_holder` alive? (`/proc/*/cmdline`; the lab holder is `python3
/// .../kar_holder2.py`.)
#[cfg(target_os = "linux")]
pub(super) fn lab_holder_running() -> bool {
    let me = std::process::id().to_string();
    std::fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()) && n != me)
        })
        .any(|entry| {
            std::fs::read(entry.path().join("cmdline")).is_ok_and(|bytes| {
                bytes
                    .split(|&b| b == 0)
                    .any(|arg| arg.windows(10).any(|w| w == b"kar_holder"))
            })
        })
}

#[cfg(not(target_os = "linux"))]
pub(super) fn lab_holder_running() -> bool {
    false
}
