//! Unit tests of the supervisor part of `leleka status`: it shows the phase, the age, the restarts and the health, and
//! warns when the status file is stale (a dead supervisor) but not when the supervisor stopped cleanly.

use super::*;
use serde_json::json;

#[test]
fn the_supervisor_part_of_status_shows_age_restarts_and_a_dead_supervisor() {
    let s = json!({
        "phase": "ready", "supervisor_pid": 7, "updated_unix": 1_000_000, "started_unix": 900_000,
        "message": "ready", "engine_restarts": 0, "restarts_total": 3, "last_restart_unix": 990_000,
        "last_restart_reason": "the engine process exited (signal: 9)",
        "health": "healthy", "log_bytes": 5 * 1024 * 1024
    });
    let fresh = render_supervisor(&s, 1_000_010);
    assert!(
        fresh.contains("phase ready (pid 7)") && fresh.contains("up 27 h 46 min"),
        "{fresh}"
    );
    assert!(
        fresh.contains("3 in total")
            && fresh.contains("signal: 9")
            && fresh.contains("health: healthy; logs 5 MiB"),
        "{fresh}"
    );
    assert!(!fresh.contains("WARNING"), "{fresh}");
    let stale = render_supervisor(&s, 1_000_000 + 3 * 3600);
    assert!(
        stale.contains("WARNING") && stale.contains("not running"),
        "{stale}"
    );
    // A supervisor that stopped cleanly is not "dead".
    let stopped = json!({"phase": "stopped", "updated_unix": 1_000_000});
    assert!(!render_supervisor(&stopped, 2_000_000).contains("WARNING"));
}
