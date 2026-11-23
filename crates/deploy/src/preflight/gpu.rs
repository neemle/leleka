//! The GPU checks: presence, driver version, architecture and memory.

use super::{Check, Facts, Gpu, Level, Needs, Profile, check, gib, pass};

/// Pushes the GPU check and, when the GPU is there, the driver, architecture and memory checks.
pub(super) fn check_gpu(facts: &Facts, profile: &Profile, needs: &Needs, checks: &mut Vec<Check>) {
    match facts.gpus.iter().find(|g| g.index == needs.gpu_index) {
        None => checks.push(missing_gpu(facts, needs)),
        Some(gpu) => {
            checks.push(found_gpu(gpu));
            checks.push(driver_check(facts, profile, gpu));
            checks.push(arch_check(needs, gpu));
            checks.push(vram_check(facts, profile, gpu));
        }
    }
}

fn missing_gpu(facts: &Facts, needs: &Needs) -> Check {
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
    let fix = if facts.wsl {
        "WSL2: install the NVIDIA Windows driver (not a Linux driver inside WSL) and run `wsl --shutdown` once; \
         nvidia-smi must work inside the distribution"
    } else {
        "install the NVIDIA driver (>= 595) and make sure `nvidia-smi` lists the GPU; \
         choose another device with --gpu N"
    };
    check("gpu", Level::Fail, "NVIDIA GPU", reason, Some(fix.into()))
}

fn found_gpu(gpu: &Gpu) -> Check {
    pass(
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
    )
}

fn driver_check(facts: &Facts, profile: &Profile, gpu: &Gpu) -> Check {
    match gpu.driver_major() {
        Some(major) if major >= profile.min_driver_major => pass(
            "driver",
            "driver version",
            format!("{} (>= {})", gpu.driver, profile.min_driver_major),
        ),
        Some(_) => driver_too_old(facts, profile, gpu),
        None => check(
            "driver",
            Level::Fail,
            "driver version",
            format!("cannot parse driver version {:?}", gpu.driver),
            None,
        ),
    }
}

fn driver_too_old(facts: &Facts, profile: &Profile, gpu: &Gpu) -> Check {
    let source = if facts.wsl {
        "the Windows driver on the host"
    } else {
        "e.g. the nvidia-driver-595 package"
    };
    check(
        "driver",
        Level::Fail,
        "driver version",
        format!(
            "{} is older than {}; the sealed PTX needs ISA 9.2 (CUDA 13.2)",
            gpu.driver, profile.min_driver_major
        ),
        Some(format!(
            "update the NVIDIA driver to {} or newer ({source})",
            profile.min_driver_major
        )),
    )
}

/// Which sealed PTX serves this card.
fn arch_check(needs: &Needs, gpu: &Gpu) -> Check {
    match gpu.sm {
        Some(sm) if (120..130).contains(&sm) => pass(
            "arch",
            "architecture",
            format!("sm_{sm}: the sealed sm_120 PTX is used as is"),
        ),
        Some(sm) if (86..120).contains(&sm) => sm86_check(sm, needs.binary_has_sm86),
        Some(sm) => check(
            "arch",
            Level::Fail,
            "architecture",
            format!("sm_{sm} is below sm_86; no sealed PTX exists for it"),
            Some("use an RTX 30-series or newer GPU".into()),
        ),
        None => check(
            "arch",
            Level::Warn,
            "architecture",
            "compute capability unknown (old nvidia-smi); assuming the profile fits".into(),
            Some("upgrade the driver so `nvidia-smi --query-gpu=compute_cap` works".into()),
        ),
    }
}

fn sm86_check(sm: u32, binary_has_sm86: Option<bool>) -> Check {
    let (level, extra, fix) = match binary_has_sm86 {
        Some(true) => (Level::Pass, "binaries built with the sm86 feature".to_owned(), None),
        Some(false) => (
            Level::Fail,
            "these binaries were built WITHOUT the sm86 feature and cannot load on this card".to_owned(),
            Some(
                "use a release built with `--features sm86` \
                 (every release made by scripts/package-release.sh is)"
                    .into(),
            ),
        ),
        None => (
            Level::Warn,
            "cannot tell whether the binaries carry the sm86 companions (no MANIFEST.json next to them)".to_owned(),
            Some("run from an unpacked release tarball, or build with `--features sm86`".into()),
        ),
    };
    check(
        "arch",
        level,
        "architecture",
        format!("sm_{sm}: sealed sm_86 companion PTX are selected at load; {extra}"),
        fix,
    )
}

fn vram_check(facts: &Facts, profile: &Profile, gpu: &Gpu) -> Check {
    if gpu.vram_total_mib < profile.min_vram_total_mib {
        return check(
            "vram",
            Level::Fail,
            "GPU memory",
            format!(
                "{} MiB total is below the {} MiB the profile {} needs",
                gpu.vram_total_mib, profile.min_vram_total_mib, profile.name
            ),
            Some("use a larger GPU or a smaller profile (--profile FILE)".into()),
        );
    }
    let budget_mib = profile.gpu_budget_bytes / (1 << 20);
    let need_mib = profile.min_vram_free_mib.unwrap_or(budget_mib);
    if gpu.vram_free_mib < need_mib {
        return vram_taken(facts, profile, gpu, need_mib);
    }
    pass(
        "vram",
        "GPU memory",
        format!("{} MiB free, budget {} MiB", gpu.vram_free_mib, budget_mib),
    )
}

fn vram_taken(facts: &Facts, profile: &Profile, gpu: &Gpu, need_mib: u64) -> Check {
    let fix = if facts.lab_holder {
        "the lab KAR holder (kar_holder*.py) is running and its jobs use the GPU: the service and the lab queue \
         exclude each other (spec node unattended.md, \"Lab mode\"); stop the holder (touch STOP in its jobs \
         directory) or run the lab jobs instead"
    } else {
        "stop the other GPU users (`nvidia-smi` lists them), or lower the budget with --gpu-budget-gib N"
    };
    check(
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
        Some(fix.into()),
    )
}
