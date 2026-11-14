//! The service host: systemd, the loopback ports, the API bind address and the runtime binaries.

use super::{Check, Facts, Level, Needs, check, pass};

pub(super) fn check_systemd(facts: &Facts, needs: &Needs, checks: &mut Vec<Check>) {
    if !needs.wants_systemd {
        return;
    }
    if facts.systemd_system && facts.tool("systemctl") {
        checks.push(pass(
            "systemd",
            "systemd",
            "systemd is PID 1 and systemctl is available".into(),
        ));
        return;
    }
    let fix = if facts.wsl {
        "WSL2: add `[boot]\\nsystemd=true` to /etc/wsl.conf and `wsl --shutdown`, or run with --foreground"
    } else {
        "use --foreground to run the service in this terminal"
    };
    checks.push(check(
        "systemd",
        Level::Fail,
        "systemd",
        "systemd is not running as the service manager here".into(),
        Some(fix.into()),
    ));
}

pub(super) fn check_ports(facts: &Facts, needs: &Needs, checks: &mut Vec<Check>) {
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
}

pub(super) fn check_api_bind(needs: &Needs, checks: &mut Vec<Check>) {
    if !needs.api_bind_open {
        return;
    }
    checks.push(check(
        "api-bind",
        Level::Warn,
        "API listen address",
        "the API is bound beyond the loopback interface; the bearer key is its only protection and there is no TLS"
            .into(),
        Some(
            "publish the port to 127.0.0.1 only (docker run -p 127.0.0.1:8081:8081) \
             or put a TLS proxy / SSH tunnel in front"
                .into(),
        ),
    ));
}

pub(super) fn check_binaries(facts: &Facts, needs: &Needs, checks: &mut Vec<Check>) {
    if !needs.require_binaries {
        return;
    }
    let missing: Vec<&str> = facts
        .binaries
        .iter()
        .filter(|(_, ok)| !**ok)
        .map(|(name, _)| name.as_str())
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
            format!("missing or not executable: {}", missing.join(", ")),
            Some(
                "run `leleka up` from the unpacked release tarball (bin/), or pass --bin-src DIR"
                    .into(),
            ),
        ));
    }
}
