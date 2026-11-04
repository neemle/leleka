//! Preflight: turn `Facts` + `Profile` + what the plan needs into pass / warn / fail checks with a fix for each.
//!
//! Pure logic over data, so it is unit-tested with synthetic hosts (server, laptop under WSL2, driver too old,
//! no cuBLAS, full disk). `leleka up` refuses to start a step that changes anything while a check fails.
use crate::{
    facts::{Facts, Gpu, is_slow_foreign_fs},
    profile::{ARCHIVE_BYTES, ExpertSource, KarSource, Profile},
};
use serde::Serialize;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Pass,
    Warn,
    Fail,
}

#[derive(Clone, Debug, Serialize)]
pub struct Check {
    pub id: &'static str,
    pub level: Level,
    pub title: String,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub profile: String,
    pub checks: Vec<Check>,
}

impl Report {
    pub fn failed(&self) -> bool {
        self.checks.iter().any(|c| c.level == Level::Fail)
    }
    pub fn count(&self, level: Level) -> usize {
        self.checks.iter().filter(|c| c.level == level).count()
    }
    pub fn render(&self) -> String {
        let mut out = format!("preflight (profile {}):\n", self.profile);
        for check in &self.checks {
            let tag = match check.level {
                Level::Pass => "ok  ",
                Level::Warn => "WARN",
                Level::Fail => "FAIL",
            };
            out.push_str(&format!("  [{tag}] {}: {}\n", check.title, check.detail));
            if check.level != Level::Pass
                && let Some(fix) = &check.fix
            {
                for line in fix.lines() {
                    out.push_str(&format!("         fix: {line}\n"));
                }
            }
        }
        out.push_str(&format!(
            "  {} failed, {} warnings, {} ok\n",
            self.count(Level::Fail),
            self.count(Level::Warn),
            self.count(Level::Pass)
        ));
        out
    }
}

/// What the plan will do, as far as it matters for the checks.
#[derive(Clone, Debug, Default)]
pub struct Needs {
    pub gpu_index: u32,
    pub assets_dir: PathBuf,
    pub state_dir: PathBuf,
    pub prefix_dir: PathBuf,
    /// Bytes of GGUF shards still to download / of KAR archive still to build (0 when present).
    pub shard_bytes_missing: u64,
    pub kar_bytes_missing: u64,
    /// Install the binaries from `bin_src` into the prefix.
    pub install_binaries: bool,
    /// cuBLAS 12 will be downloaded when the host has none.
    pub may_install_cublas: bool,
    pub cublas_download_bytes: u64,
    pub wants_systemd: bool,
    pub service_ports: Vec<(String, u16)>,
    pub require_binaries: bool,
    /// The release manifest lists the `sm86` feature (companion PTX for cc 8.6 <= cc < 12.0), when known.
    pub binary_has_sm86: Option<bool>,
    /// Ports already owned by this deployment's own running service are not conflicts.
    pub service_running: bool,
    /// The public API is bound beyond the loopback interface (`--api-bind`).
    pub api_bind_open: bool,
    /// The sealed archive comes from the parent process (`--kar-fd`): the service does not copy it.
    pub kar_fd_inherited: bool,
    /// Expert profile present, and its digest is the pinned one (only meaningful for profiles that name one).
    pub expert_profile: Option<ExpertProfileState>,
    /// The resource preset's numbers (`resources.rs`); its shortfalls are reported as checks.
    pub resources: Option<crate::resources::ResourcePlan>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertProfileState {
    Absent,
    Valid,
    WrongDigest,
    /// `--no-expert-tier`: the operator switched the tier off on purpose.
    OptedOut,
}

const GIB: u64 = 1 << 30;

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

fn check(
    id: &'static str,
    level: Level,
    title: &str,
    detail: String,
    fix: Option<String>,
) -> Check {
    Check {
        id,
        level,
        title: title.to_owned(),
        detail,
        fix,
    }
}

fn pass(id: &'static str, title: &str, detail: String) -> Check {
    check(id, Level::Pass, title, detail, None)
}

pub fn evaluate(facts: &Facts, profile: &Profile, needs: &Needs) -> Report {
    let mut checks = Vec::new();

    // 1. platform
    let windows = facts.os == "windows";
    if (facts.os == "linux" || windows) && facts.arch == "x86_64" {
        checks.push(pass(
            "platform",
            "platform",
            if windows {
                "windows x86_64 (native engine)"
            } else {
                "linux x86_64"
            }
            .into(),
        ));
    } else {
        checks.push(check(
            "platform",
            Level::Fail,
            "platform",
            format!(
                "{}/{} is not supported; the CUDA runtime is Linux x86_64 (or WSL2) and Windows x86_64 only",
                facts.os, facts.arch
            ),
            Some("run on a Linux or Windows x86_64 host".into()),
        ));
        // Nothing else can be judged on another OS.
        return Report {
            profile: profile.name.clone(),
            checks,
        };
    }

    // 2. GPU, driver, architecture, VRAM
    let gpu: Option<&Gpu> = facts.gpus.iter().find(|g| g.index == needs.gpu_index);
    match gpu {
        None => {
            let reason = if !facts.nvidia_smi_found {
                "nvidia-smi was not found".to_owned()
            } else if let Some(error) = &facts.nvidia_smi_error {
                format!("nvidia-smi failed: {error}")
            } else {
                format!(
                    "GPU {} is not present (found {} GPU(s))",
                    needs.gpu_index,
                    facts.gpus.len()
                )
            };
            checks.push(check(
                "gpu",
                Level::Fail,
                "NVIDIA GPU",
                reason,
                Some(if facts.wsl {
                    "WSL2: install the NVIDIA Windows driver (not a Linux driver inside WSL) and run `wsl --shutdown` once; nvidia-smi must work inside the distribution".into()
                } else {
                    "install the NVIDIA driver (>= 595) and make sure `nvidia-smi` lists the GPU; choose another device with --gpu N".into()
                }),
            ));
        }
        Some(gpu) => {
            checks.push(pass(
                "gpu",
                "NVIDIA GPU",
                format!(
                    "{} (GPU {}, sm_{}, {} MiB, {} MiB free)",
                    gpu.name,
                    gpu.index,
                    gpu.sm.map_or("?".into(), |sm| sm.to_string()),
                    gpu.vram_total_mib,
                    gpu.vram_free_mib
                ),
            ));
            // driver
            match gpu.driver_major() {
                Some(major) if major >= profile.min_driver_major => checks.push(pass(
                    "driver",
                    "driver version",
                    format!("{} (>= {})", gpu.driver, profile.min_driver_major),
                )),
                Some(_) => checks.push(check(
                    "driver",
                    Level::Fail,
                    "driver version",
                    format!(
                        "{} is older than {}; the sealed PTX needs ISA 9.2 (CUDA 13.2)",
                        gpu.driver, profile.min_driver_major
                    ),
                    Some(format!(
                        "update the NVIDIA driver to {} or newer ({})",
                        profile.min_driver_major,
                        if facts.wsl {
                            "the Windows driver on the host"
                        } else {
                            "e.g. the nvidia-driver-595 package"
                        }
                    )),
                )),
                None => checks.push(check(
                    "driver",
                    Level::Fail,
                    "driver version",
                    format!("cannot parse driver version {:?}", gpu.driver),
                    None,
                )),
            }
            // architecture -> which sealed PTX serves this card
            match gpu.sm {
                Some(sm) if (120..130).contains(&sm) => checks.push(pass(
                    "arch",
                    "architecture",
                    format!("sm_{sm}: the sealed sm_120 PTX is used as is"),
                )),
                Some(sm) if (86..120).contains(&sm) => {
                    let (level, extra, fix) = match needs.binary_has_sm86 {
                        Some(true) => (Level::Pass, "binaries built with the sm86 feature".to_owned(), None),
                        Some(false) => (
                            Level::Fail,
                            "these binaries were built WITHOUT the sm86 feature and cannot load on this card".to_owned(),
                            Some("use a release built with `--features sm86` (every release made by scripts/package-release.sh is)".into()),
                        ),
                        None => (
                            Level::Warn,
                            "cannot tell whether the binaries carry the sm86 companions (no MANIFEST.json next to them)".to_owned(),
                            Some("run from an unpacked release tarball, or build with `--features sm86`".into()),
                        ),
                    };
                    checks.push(check(
                        "arch",
                        level,
                        "architecture",
                        format!(
                            "sm_{sm}: sealed sm_86 companion PTX are selected at load; {extra}"
                        ),
                        fix,
                    ));
                }
                Some(sm) => checks.push(check(
                    "arch",
                    Level::Fail,
                    "architecture",
                    format!("sm_{sm} is below sm_86; no sealed PTX exists for it"),
                    Some("use an RTX 30-series or newer GPU".into()),
                )),
                None => checks.push(check(
                    "arch",
                    Level::Warn,
                    "architecture",
                    "compute capability unknown (old nvidia-smi); assuming the profile fits".into(),
                    Some("upgrade the driver so `nvidia-smi --query-gpu=compute_cap` works".into()),
                )),
            }
            // VRAM
            if gpu.vram_total_mib < profile.min_vram_total_mib {
                checks.push(check(
                    "vram",
                    Level::Fail,
                    "GPU memory",
                    format!(
                        "{} MiB total is below the {} MiB the profile {} needs",
                        gpu.vram_total_mib, profile.min_vram_total_mib, profile.name
                    ),
                    Some("use a larger GPU or a smaller profile (--profile FILE)".into()),
                ));
            } else {
                let budget_mib = profile.gpu_budget_bytes / (1 << 20);
                let need_mib = profile.min_vram_free_mib.unwrap_or(budget_mib);
                if gpu.vram_free_mib < need_mib {
                    checks.push(check(
                        "vram",
                        Level::Fail,
                        "GPU memory",
                        format!(
                            "{} MiB free but the engine needs {} MiB (budget {}); another process holds {} MiB",
                            gpu.vram_free_mib,
                            need_mib,
                            gib(profile.gpu_budget_bytes),
                            gpu.vram_total_mib.saturating_sub(gpu.vram_free_mib)
                        ),
                        Some(if facts.lab_holder {
                            "the lab KAR holder (kar_holder*.py) is running and its jobs use the GPU: the service and the lab queue exclude each other (docs/unattended.md, \"Lab mode\"); stop the holder (touch STOP in its jobs directory) or run the lab jobs instead".into()
                        } else {
                            "stop the other GPU users (`nvidia-smi` lists them), or lower the budget with --gpu-budget-gib N".into()
                        }),
                    ));
                } else {
                    checks.push(pass(
                        "vram",
                        "GPU memory",
                        format!("{} MiB free, budget {} MiB", gpu.vram_free_mib, budget_mib),
                    ));
                }
            }
        }
    }

    // 2b. resource preset
    if let Some(plan) = &needs.resources {
        if plan.problems.is_empty() {
            checks.push(pass(
                "resources",
                "resource preset",
                format!(
                    "{}: {} CPU workers, VRAM budget {} MiB",
                    plan.preset.as_str(),
                    plan.cpu_workers
                        .map_or("default".to_owned(), |w| w.to_string()),
                    plan.gpu_budget_bytes / (1 << 20)
                ),
            ));
        } else {
            for problem in &plan.problems {
                checks.push(check(
                    "resources",
                    Level::Fail,
                    "resource preset",
                    problem.clone(),
                    Some("rerun with --preset dedicated, or free the resource named above".into()),
                ));
            }
        }
        for warning in &plan.warnings {
            checks.push(check(
                "resources",
                Level::Warn,
                "resource preset",
                warning.clone(),
                None,
            ));
        }
    }

    // 3. RAM
    let ram = &facts.memory;
    // An inherited sealed archive is already counted in the parent's memory: only the engine's own need remains.
    let min_available = if needs.kar_fd_inherited {
        profile
            .min_ram_available()
            .saturating_sub(profile.memfd_bytes())
            .max(4 * GIB)
    } else {
        profile.min_ram_available()
    };
    if ram.available == 0 && ram.total == 0 {
        checks.push(check(
            "ram",
            Level::Fail,
            "memory",
            "cannot read /proc/meminfo".into(),
            Some("mount /proc".into()),
        ));
    } else {
        let mut level = Level::Pass;
        let mut problems = Vec::new();
        if ram.total < profile.min_ram_total_bytes {
            level = Level::Fail;
            problems.push(format!(
                "{} total is below the {} the profile needs",
                gib(ram.total),
                gib(profile.min_ram_total_bytes)
            ));
        }
        if ram.available < min_available {
            level = Level::Fail;
            problems.push(format!(
                "{} available is below the {} needed to start (kar_source={})",
                gib(ram.available),
                gib(min_available),
                profile.kar_source.as_str()
            ));
        }
        if let Some(limit) = facts.cgroup_memory_max
            && limit < min_available
        {
            level = Level::Fail;
            problems.push(format!(
                "the cgroup memory limit {} is below the {} needed",
                gib(limit),
                gib(min_available)
            ));
        }
        let fix = if level == Level::Fail {
            Some(if facts.wsl {
                let want = profile.wsl_memory_gib.unwrap_or(32);
                format!(
                    "WSL2 gives this VM only {} of RAM. In %UserProfile%\\.wslconfig put:\n[wsl2]\nmemory={want}GB\nswap=8GB\nthen run `wsl --shutdown` from Windows and start the distribution again",
                    gib(ram.total)
                )
            } else if profile.kar_source == KarSource::Memfd {
                "free memory (the sealed archive copy needs the whole archive in RAM), or use the file-backed profile --profile rtx3080-16g if the GPU fits it".into()
            } else {
                "free memory or add RAM".into()
            })
        } else {
            None
        };
        if problems.is_empty() {
            problems.push(format!(
                "{} total, {} available",
                gib(ram.total),
                gib(ram.available)
            ));
        }
        checks.push(check("ram", level, "memory", problems.join("; "), fix));
    }

    // 4. KAR source prerequisites
    if windows {
        if profile.kar_source == KarSource::Memfd {
            checks.push(check(
                "memfd",
                Level::Fail,
                "KAR source",
                format!("the profile {} holds the archive in a sealed memfd, which Windows does not have", profile.name),
                Some("use a profile with kar_source=file (rtx3080-16g), or the WSL2 route".into()),
            ));
        } else {
            checks.push(pass(
                "memfd",
                "KAR file mode",
                "the archive is opened read-only (shared for reading only) from the model volume"
                    .into(),
            ));
        }
        if profile.expert_source == ExpertSource::Resident {
            checks.push(check(
                "expert-source",
                Level::Fail,
                "expert source",
                format!("the profile {} copies the experts into locked RAM; the Windows engine serves them from memory-mapped shards only", profile.name),
                Some("use a profile with expert_source=mapped (rtx3080-16g)".into()),
            ));
        }
    } else if profile.kar_source == KarSource::Memfd {
        if facts.proc_fd && facts.memfd_ok {
            checks.push(pass(
                "memfd",
                "sealed memfd",
                "memfd_create with sealing works and /proc/self/fd is mounted".into(),
            ));
        } else {
            checks.push(check(
                "memfd",
                Level::Fail,
                "sealed memfd",
                format!(
                    "{}{}",
                    if facts.proc_fd { "" } else { "/proc/self/fd is not mounted; " },
                    if facts.memfd_ok { "" } else { "memfd_create with F_SEAL_* failed (kernel < 3.17 or a seccomp filter)" }
                ),
                Some("run on a host kernel with memfd sealing; in a container allow memfd_create (default Docker seccomp does) and mount /proc".into()),
            ));
        }
    } else if facts.proc_fd {
        checks.push(pass(
            "memfd",
            "KAR file mode",
            "the archive is opened read-only from the model volume".into(),
        ));
    } else {
        checks.push(check(
            "memfd",
            Level::Warn,
            "KAR file mode",
            "/proc/self/fd is not mounted".into(),
            Some("mount /proc".into()),
        ));
    }

    // 5. cuBLAS 12
    let blas = facts.lib("libcublas.so.12");
    let blas_lt = facts.lib("libcublasLt.so.12");
    let (blas_name, blas_lt_name, cuda_name) = if windows {
        ("cublas64_12.dll", "cublasLt64_12.dll", "nvcuda.dll")
    } else {
        ("libcublas.so.12", "libcublasLt.so.12", "libcuda.so.1")
    };
    match (blas, blas_lt) {
        (Some(path), Some(_)) => checks.push(pass(
            "cublas",
            "cuBLAS 12",
            format!("{blas_name} and {blas_lt_name} found ({})", path.display()),
        )),
        _ if needs.may_install_cublas => {
            let mut missing = Vec::new();
            if blas.is_none() {
                missing.push(blas_name);
            }
            if blas_lt.is_none() {
                missing.push(blas_lt_name);
            }
            let tools_ok = (facts.tool("curl") || facts.tool("wget")) && facts.tool("tar") && facts.tool("xz");
            checks.push(check(
                "cublas",
                if tools_ok { Level::Warn } else { Level::Fail },
                "cuBLAS 12",
                format!(
                    "{} not found; the pinned NVIDIA redistributable (~{} MiB) will be downloaded into the prefix{}",
                    missing.join(", "),
                    needs.cublas_download_bytes / (1 << 20),
                    if tools_ok { "" } else { ", but curl/wget, tar and xz are required for that" }
                ),
                Some("apt install curl xz-utils (or pass --cublas-dir DIR with CUDA 12 cuBLAS), or --no-install-cublas to supply it yourself".into()),
            ));
        }
        _ => checks.push(check(
            "cublas",
            Level::Fail,
            "cuBLAS 12",
            format!("{blas_name} / {blas_lt_name} not found; leleka-inference loads them by name"),
            Some(if windows {
                "pass --cublas-dir DIR with the two CUDA 12 cuBLAS DLLs (from a CUDA 12.x toolkit's bin folder or the NVIDIA libcublas 12.9.1.4 windows-x86_64 redistributable zip, docs/windows.md); `leleka run` makes the engine's loader search that directory".into()
            } else {
                "pass --cublas-dir DIR (CUDA 12 cuBLAS), drop --no-install-cublas to let `up` download the pinned 12.9.1.4 redistributable, or apt install libcublas12".into()
            }),
        )),
    }
    match facts.lib("libcuda.so.1") {
        Some(path) => checks.push(pass("libcuda", "CUDA driver library", format!("{}", path.display()))),
        None => checks.push(check(
            "libcuda",
            Level::Warn,
            "CUDA driver library",
            format!("{cuda_name} was not found by the library search (the engine loads it)"),
            Some(if windows {
                "install the NVIDIA display driver (nvcuda.dll comes with it)".into()
            } else if facts.wsl {
                "WSL2 provides it in /usr/lib/wsl/lib; make sure that directory is not removed from the loader path".into()
            } else {
                "install the NVIDIA driver's libcuda (nvidia-utils / libnvidia-compute packages)".into()
            }),
        )),
    }

    // 6. WSL specifics
    if facts.wsl {
        let slow: Vec<String> = ["assets", "state", "prefix"]
            .iter()
            .filter_map(|key| facts.dirs.get(*key))
            .filter(|dir| dir.fs_type.as_deref().is_some_and(is_slow_foreign_fs))
            .map(|dir| {
                format!(
                    "{} ({})",
                    dir.path.display(),
                    dir.fs_type.as_deref().unwrap_or("?")
                )
            })
            .collect();
        if slow.is_empty() {
            checks.push(pass(
                "wsl",
                "WSL2",
                "model volume is on the Linux file system".into(),
            ));
        } else {
            checks.push(check(
                "wsl",
                Level::Fail,
                "WSL2 file system",
                format!("{} is on a Windows/network mount; mapped and direct reads are far too slow there", slow.join(", ")),
                Some("put --assets (and --state-dir) on the WSL ext4 disk, e.g. under ~/leleka, not under /mnt/c".into()),
            ));
        }
    }

    // 7. disk space
    let mut disk_problems = Vec::new();
    let mut disk_notes = Vec::new();
    let mut by_volume: Vec<(String, u64, u64)> = Vec::new(); // (label, need, free)
    let assets_need = needs.shard_bytes_missing + needs.kar_bytes_missing + 2 * GIB;
    let state_need = 2 * GIB;
    let prefix_need = if needs.install_binaries || needs.may_install_cublas {
        GIB + if needs.may_install_cublas && blas.is_none() {
            2 * GIB
        } else {
            0
        }
    } else {
        0
    };
    for (key, need) in [
        ("assets", assets_need),
        ("state", state_need),
        ("prefix", prefix_need),
    ] {
        if let Some(dir) = facts.dirs.get(key) {
            match dir.free_bytes {
                Some(free) => by_volume.push((format!("{key} {}", dir.path.display()), need, free)),
                None => {
                    disk_notes.push(format!("cannot read free space of {}", dir.path.display()))
                }
            }
        }
    }
    for (label, need, free) in &by_volume {
        if free < need {
            disk_problems.push(format!(
                "{label}: {} free, {} needed",
                gib(*free),
                gib(*need)
            ));
        }
    }
    if disk_problems.is_empty() {
        let summary: Vec<String> = by_volume
            .iter()
            .map(|(label, need, free)| {
                format!("{label}: {} free (need {})", gib(*free), gib(*need))
            })
            .collect();
        checks.push(pass(
            "disk",
            "disk space",
            [summary, disk_notes].concat().join("; "),
        ));
    } else {
        checks.push(check(
            "disk",
            Level::Fail,
            "disk space",
            disk_problems.join("; "),
            Some(format!(
                "the first run needs about {} on the model volume (shards {}, archive {}); point --assets at a larger volume. Nothing was downloaded yet",
                gib(needs.shard_bytes_missing + needs.kar_bytes_missing),
                gib(needs.shard_bytes_missing),
                gib(needs.kar_bytes_missing.min(ARCHIVE_BYTES + ARCHIVE_BYTES / 5))
            )),
        ));
    }

    // 8. tools and service manager
    if needs.wants_systemd {
        if facts.systemd_system && facts.tool("systemctl") {
            checks.push(pass(
                "systemd",
                "systemd",
                "systemd is PID 1 and systemctl is available".into(),
            ));
        } else {
            checks.push(check(
                "systemd",
                Level::Fail,
                "systemd",
                "systemd is not running as the service manager here".into(),
                Some(if facts.wsl {
                    "WSL2: add `[boot]\\nsystemd=true` to /etc/wsl.conf and `wsl --shutdown`, or run with --foreground".into()
                } else {
                    "use --foreground to run the service in this terminal".into()
                }),
            ));
        }
    }

    // 9. ports
    let busy: Vec<String> = needs
        .service_ports
        .iter()
        .filter(|(_, port)| facts.busy_ports.contains(port))
        .map(|(name, port)| format!("{name} {port}"))
        .collect();
    if busy.is_empty() {
        checks.push(pass("ports", "loopback ports", "free".into()));
    } else if needs.service_running {
        checks.push(pass(
            "ports",
            "loopback ports",
            format!("{} in use by the running Leleka service", busy.join(", ")),
        ));
    } else {
        checks.push(check(
            "ports",
            Level::Fail,
            "loopback ports",
            format!("already in use: {}", busy.join(", ")),
            Some("stop the other listener or pick other ports with --api-port / --engine-port / --daemon-port".into()),
        ));
    }

    if needs.api_bind_open {
        checks.push(check(
            "api-bind",
            Level::Warn,
            "API listen address",
            "the API is bound beyond the loopback interface; the bearer key is its only protection and there is no TLS".into(),
            Some("publish the port to 127.0.0.1 only (docker run -p 127.0.0.1:8081:8081) or put a TLS proxy / SSH tunnel in front".into()),
        ));
    }

    // 10. binaries
    if needs.require_binaries {
        let missing: Vec<&String> = facts
            .binaries
            .iter()
            .filter(|(_, ok)| !**ok)
            .map(|(name, _)| name)
            .collect();
        if missing.is_empty() {
            checks.push(pass(
                "binaries",
                "binaries",
                "all six runtime binaries are present".into(),
            ));
        } else {
            checks.push(check(
                "binaries",
                Level::Fail,
                "binaries",
                format!("missing or not executable: {}", missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")),
                Some("run `leleka up` from the unpacked release tarball (bin/), or pass --bin-src DIR".into()),
            ));
        }
    }

    // 11. gated assets / credentials hints
    if (needs.shard_bytes_missing > 0) && !facts.hf_token_set {
        checks.push(check(
            "hf-token",
            Level::Warn,
            "Hugging Face token",
            "HF_TOKEN is not set; the pinned shard repository is fetched anonymously".into(),
            Some("if the download answers 401/403, export HF_TOKEN=... (it is only sent to https://huggingface.co and never printed)".into()),
        ));
    }
    if let Some(relative) = profile.expert_profile.as_deref() {
        let pinned =
            crate::expert_profile::short_digest(crate::expert_profile::expected_digest(profile));
        let path = needs.assets_dir.join(relative).display().to_string();
        let way_out = "run `leleka up` (it installs the pinned table that is embedded in the binary, or downloads it, and checks the digest), or pass --expert-profile-file PATH offline; --no-expert-tier accepts the slower decode";
        match &needs.expert_profile {
            Some(ExpertProfileState::Valid) => checks.push(pass(
                "expert-profile",
                "VRAM expert tier",
                format!("ON: {path} has the pinned sha256 {pinned}"),
            )),
            Some(ExpertProfileState::Absent) => checks.push(check(
                "expert-profile",
                Level::Warn,
                "VRAM expert tier",
                format!("OFF until installed: {path} is not in the assets directory; without the ranked table the engine runs without the VRAM expert tier (much slower)"),
                Some(way_out.into()),
            )),
            Some(ExpertProfileState::WrongDigest) => checks.push(check(
                "expert-profile",
                Level::Warn,
                "VRAM expert tier",
                format!("OFF: {path} does not have the pinned sha256 {pinned}; it will not be used (much slower)"),
                Some(format!("move that file aside, then {way_out}")),
            )),
            Some(ExpertProfileState::OptedOut) => checks.push(check(
                "expert-profile",
                Level::Warn,
                "VRAM expert tier",
                "OFF: --no-expert-tier was given; decode is much slower than with the ranked table".into(),
                None,
            )),
            None => {}
        }
    }

    Report {
        profile: profile.name.clone(),
        checks,
    }
}

#[cfg(test)]
mod tests {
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
}
