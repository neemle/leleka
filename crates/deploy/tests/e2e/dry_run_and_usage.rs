//! `--dry-run`, a failing preflight and the `profiles` and usage commands.

use crate::harness::*;
use leleka_deploy::profile::Profile;
use std::process::Command as Process;

// -----------------------------------------------------------------------------------------------------------
// the command line

#[test]
fn dry_run_prints_the_plan_and_changes_nothing() {
    let fixture = Fixture::new("dry");
    let bin = fixture.root.join("bin");
    fixture.install_fake_binaries(&bin);
    let output = Process::new(LELEKA)
        .args([
            "up",
            "--dry-run",
            "--profile",
            "rtx5090-32g",
            "--mode",
            "foreground",
            "--assets",
        ])
        .arg(&fixture.dirs.assets)
        .arg("--state-dir")
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--bin-src")
        .arg(&bin)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stdout.contains("plan:") && stdout.contains("engine command the service runs:"),
        "{stdout}"
    );
    assert!(
        stdout.contains("--kar-archive-fd {FD}")
            && stdout.contains("nothing was changed (--dry-run)"),
        "{stdout}"
    );
    assert!(
        stderr.contains("preflight (profile rtx5090-32g)"),
        "{stderr}"
    );
    for path in [
        &fixture.dirs.assets,
        &fixture.dirs.state,
        &fixture.dirs.prefix,
    ] {
        assert!(!path.exists(), "--dry-run created {}", path.display());
    }
    // --json is one parseable document with the steps.
    let output = Process::new(LELEKA)
        .args([
            "up",
            "--dry-run",
            "--json",
            "--profile",
            "rtx5090-32g",
            "--mode",
            "foreground",
            "--assets",
        ])
        .arg(&fixture.dirs.assets)
        .arg("--state-dir")
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--bin-src")
        .arg(&bin)
        .output()
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["profile"], "rtx5090-32g");
    assert!(
        json["steps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["id"] == "kar")
    );
}

#[test]
fn a_failing_preflight_stops_before_any_change_and_says_how_to_fix_it() {
    let fixture = Fixture::new("preflight-fail");
    let bin = fixture.root.join("bin");
    fixture.install_fake_binaries(&bin);
    // The server profile on a 16 GB card (or on a host without a GPU) cannot pass the GPU memory check.
    let output = Process::new(LELEKA)
        .args([
            "up",
            "--profile",
            "rtx5090-32g",
            "--mode",
            "none",
            "--assets",
        ])
        .arg(&fixture.dirs.assets)
        .arg("--state-dir")
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--bin-src")
        .arg(&bin)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("[FAIL]") && stderr.contains("fix:"),
        "{stderr}"
    );
    assert!(stderr.contains("nothing was changed"), "{stderr}");
    for path in [
        &fixture.dirs.assets,
        &fixture.dirs.state,
        &fixture.dirs.prefix,
    ] {
        assert!(
            !path.exists(),
            "a failed preflight created {}",
            path.display()
        );
    }
}

#[test]
fn profiles_and_usage_commands() {
    let list = Process::new(LELEKA).arg("profiles").output().unwrap();
    let text = String::from_utf8_lossy(&list.stdout);
    assert!(
        text.contains("rtx5090-32g") && text.contains("rtx3080-16g"),
        "{text}"
    );
    let show = Process::new(LELEKA)
        .args(["profiles", "show", "rtx3080-16g"])
        .output()
        .unwrap();
    let profile: Profile = serde_json::from_slice(&show.stdout).unwrap();
    assert_eq!(
        profile.context_tokens, 262144,
        "the shipped laptop profile is the owner's 256k workload (crates/deploy/src/profile.rs)"
    );
    let bad = Process::new(LELEKA)
        .args(["up", "--bogus"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("unknown option"));
}
