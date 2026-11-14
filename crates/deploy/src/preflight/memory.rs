//! The RAM check: the total, the available memory and the cgroup limit against what the profile needs to start.

use super::{Check, Facts, GIB, KarSource, Level, Needs, Profile, check, gib};

pub(super) fn check_ram(facts: &Facts, profile: &Profile, needs: &Needs, checks: &mut Vec<Check>) {
    let ram = &facts.memory;
    if ram.available == 0 && ram.total == 0 {
        checks.push(check(
            "ram",
            Level::Fail,
            "memory",
            "cannot read /proc/meminfo".into(),
            Some("mount /proc".into()),
        ));
        return;
    }
    let mut problems = ram_problems(facts, profile, min_available(profile, needs));
    let (level, fix) = if problems.is_empty() {
        problems.push(format!(
            "{} total, {} available",
            gib(ram.total),
            gib(ram.available)
        ));
        (Level::Pass, None)
    } else {
        (Level::Fail, Some(ram_fix(facts, profile)))
    };
    checks.push(check("ram", level, "memory", problems.join("; "), fix));
}

/// An inherited sealed archive is already counted in the parent's memory: only the engine's own need remains.
fn min_available(profile: &Profile, needs: &Needs) -> u64 {
    if needs.kar_fd_inherited {
        profile
            .min_ram_available()
            .saturating_sub(profile.memfd_bytes())
            .max(4 * GIB)
    } else {
        profile.min_ram_available()
    }
}

fn ram_problems(facts: &Facts, profile: &Profile, min_available: u64) -> Vec<String> {
    let ram = &facts.memory;
    let mut problems = Vec::new();
    if ram.total < profile.min_ram_total_bytes {
        problems.push(format!(
            "{} total is below the {} the profile needs",
            gib(ram.total),
            gib(profile.min_ram_total_bytes)
        ));
    }
    if ram.available < min_available {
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
        problems.push(format!(
            "the cgroup memory limit {} is below the {} needed",
            gib(limit),
            gib(min_available)
        ));
    }
    problems
}

fn ram_fix(facts: &Facts, profile: &Profile) -> String {
    if facts.wsl {
        let want = profile.wsl_memory_gib.unwrap_or(32);
        format!(
            "WSL2 gives this VM only {} of RAM. In %UserProfile%\\.wslconfig put:\n[wsl2]\nmemory={want}GB\nswap=8GB\n\
             then run `wsl --shutdown` from Windows and start the distribution again",
            gib(facts.memory.total)
        )
    } else if profile.kar_source == KarSource::Memfd {
        "free memory (the sealed archive copy needs the whole archive in RAM), or use the file-backed profile \
         --profile rtx3080-16g if the GPU fits it"
            .into()
    } else {
        "free memory or add RAM".into()
    }
}
