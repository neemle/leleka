//! The KAR source prerequisites: a sealed memfd on Linux, a read-only archive file elsewhere.

use super::{Check, ExpertSource, Facts, KarSource, Level, Profile, check, pass};

pub(super) fn check_kar_source(facts: &Facts, profile: &Profile, checks: &mut Vec<Check>) {
    if facts.os == "windows" {
        checks.push(windows_memfd(profile));
        checks.extend(windows_expert_source(profile));
    } else if profile.kar_source == KarSource::Memfd {
        checks.push(sealed_memfd(facts));
    } else {
        checks.push(file_mode(facts));
    }
}

fn windows_memfd(profile: &Profile) -> Check {
    if profile.kar_source != KarSource::Memfd {
        return pass(
            "memfd",
            "KAR file mode",
            "the archive is opened read-only (shared for reading only) from the model volume"
                .into(),
        );
    }
    check(
        "memfd",
        Level::Fail,
        "KAR source",
        format!(
            "the profile {} holds the archive in a sealed memfd, which Windows does not have",
            profile.name
        ),
        Some("use a profile with kar_source=file (rtx3080-16g), or the WSL2 route".into()),
    )
}

fn windows_expert_source(profile: &Profile) -> Option<Check> {
    if profile.expert_source != ExpertSource::Resident {
        return None;
    }
    Some(check(
        "expert-source",
        Level::Fail,
        "expert source",
        format!(
            "the profile {} copies the experts into locked RAM; \
             the Windows engine serves them from memory-mapped shards only",
            profile.name
        ),
        Some("use a profile with expert_source=mapped (rtx3080-16g)".into()),
    ))
}

fn sealed_memfd(facts: &Facts) -> Check {
    if facts.proc_fd && facts.memfd_ok {
        return pass(
            "memfd",
            "sealed memfd",
            "memfd_create with sealing works and /proc/self/fd is mounted".into(),
        );
    }
    let fix = "run on a host kernel with memfd sealing; in a container allow memfd_create \
               (default Docker seccomp does) and mount /proc";
    check(
        "memfd",
        Level::Fail,
        "sealed memfd",
        memfd_failure(facts),
        Some(fix.into()),
    )
}

fn memfd_failure(facts: &Facts) -> String {
    let proc = if facts.proc_fd {
        ""
    } else {
        "/proc/self/fd is not mounted; "
    };
    let seals = if facts.memfd_ok {
        ""
    } else {
        "memfd_create with F_SEAL_* failed (kernel < 3.17 or a seccomp filter)"
    };
    format!("{proc}{seals}")
}

fn file_mode(facts: &Facts) -> Check {
    if facts.proc_fd {
        return pass(
            "memfd",
            "KAR file mode",
            "the archive is opened read-only from the model volume".into(),
        );
    }
    check(
        "memfd",
        Level::Warn,
        "KAR file mode",
        "/proc/self/fd is not mounted".into(),
        Some("mount /proc".into()),
    )
}
