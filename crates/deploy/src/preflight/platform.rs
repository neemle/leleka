//! The platform check: the CUDA runtime runs on Linux x86_64 (or WSL2) and on Windows x86_64 only.

use super::{Check, Facts, Level, check, pass};

/// Pushes the platform check; `false` when nothing else can be judged on this OS.
pub(super) fn check_platform(facts: &Facts, checks: &mut Vec<Check>) -> bool {
    let windows = facts.os == "windows";
    if (facts.os == "linux" || windows) && facts.arch == "x86_64" {
        let detail = if windows {
            "windows x86_64 (native engine)"
        } else {
            "linux x86_64"
        };
        checks.push(pass("platform", "platform", detail.into()));
        return true;
    }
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
    false
}
