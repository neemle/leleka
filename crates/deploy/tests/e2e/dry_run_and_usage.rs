//! `--dry-run`, a failing preflight and the `profiles` and usage commands.

use crate::harness::*;
use leleka_deploy::profile::Profile;
use std::process::Command as Process;

// -----------------------------------------------------------------------------------------------------------
// the command line

/// `leleka up --dry-run [extra] --profile rtx5090-32g --mode foreground` on the fixture's directories, on the stated
/// `host` (`LELEKA_TEST_HOST`).
fn dry_run(fixture: &Fixture, bin: &std::path::Path, host: &str, extra: &[&str]) -> std::process::Output {
    Process::new(LELEKA)
        .env(TEST_HOST, host)
        .args(["up", "--dry-run"])
        .args(extra)
        .args(["--profile", "rtx5090-32g", "--mode", "foreground", "--assets"])
        .arg(&fixture.dirs.assets)
        .arg("--state-dir")
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--bin-src")
        .arg(bin)
        .output()
        .unwrap()
}

#[test]
fn dry_run_prints_the_plan_and_changes_nothing() {
    let fixture = Fixture::new("dry");
    let bin = fixture.root.join("bin");
    fixture.install_fake_binaries(&bin);
    let output = dry_run(&fixture, &bin, &big_host(&[rtx5090()]), &[]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("plan:") && stdout.contains("engine command the service runs:"), "{stdout}");
    assert!(stdout.contains("--kar-archive-fd {FD}") && stdout.contains("nothing was changed (--dry-run)"), "{stdout}");
    assert!(stderr.contains("preflight (profile rtx5090-32g)"), "{stderr}");
    assert_no_directory_exists(&fixture, "--dry-run created");
    check_json_is_one_document_with_the_steps(&fixture, &bin);
}

/// The reason the dry run used to fail on a hosted runner: the planner pins the archive in RAM on a host that has the
/// RAM and maps it from the file on one that has not, so the plan follows the host and the host must be stated.
#[test]
fn dry_run_on_a_host_with_little_ram_plans_the_file_archive_form() {
    let fixture = Fixture::new("dry-small");
    let bin = fixture.root.join("bin");
    fixture.install_fake_binaries(&bin);
    let output = dry_run(&fixture, &bin, &small_host(&[rtx5090()]), &[]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("--kar-archive-file") && !stdout.contains("--kar-archive-fd {FD}"), "{stdout}");
    assert_no_directory_exists(&fixture, "--dry-run created");
}

fn assert_no_directory_exists(fixture: &Fixture, what: &str) {
    for path in [&fixture.dirs.assets, &fixture.dirs.state, &fixture.dirs.prefix] {
        assert!(!path.exists(), "{what} {}", path.display());
    }
}

fn check_json_is_one_document_with_the_steps(fixture: &Fixture, bin: &std::path::Path) {
    // --json is one parseable document with the steps.
    let output = dry_run(fixture, bin, &big_host(&[rtx5090()]), &["--json"]);
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["profile"], "rtx5090-32g");
    assert!(json["steps"].as_array().unwrap().iter().any(|s| s["id"] == "kar"));
}

/// The server profile on a 16 GB card cannot pass the GPU memory check, whatever else the host has.
fn up_with_the_server_profile(fixture: &Fixture, bin: &std::path::Path) -> std::process::Output {
    Process::new(LELEKA)
        .env(TEST_HOST, big_host(&[rtx3080_laptop()]))
        .args(["up", "--profile", "rtx5090-32g", "--mode", "none", "--assets"])
        .arg(&fixture.dirs.assets)
        .arg("--state-dir")
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--bin-src")
        .arg(bin)
        .output()
        .unwrap()
}

#[test]
fn a_failing_preflight_stops_before_any_change_and_says_how_to_fix_it() {
    let fixture = Fixture::new("preflight-fail");
    let bin = fixture.root.join("bin");
    fixture.install_fake_binaries(&bin);
    let output = up_with_the_server_profile(&fixture, &bin);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("[FAIL]") && stderr.contains("fix:"), "{stderr}");
    assert!(stderr.contains("nothing was changed"), "{stderr}");
    assert_no_directory_exists(&fixture, "a failed preflight created");
}

#[test]
fn profiles_and_usage_commands() {
    let list = Process::new(LELEKA).arg("profiles").output().unwrap();
    let text = String::from_utf8_lossy(&list.stdout);
    assert!(text.contains("rtx5090-32g") && text.contains("rtx3080-16g"), "{text}");
    let show = Process::new(LELEKA).args(["profiles", "show", "rtx3080-16g"]).output().unwrap();
    let profile: Profile = serde_json::from_slice(&show.stdout).unwrap();
    assert_eq!(
        profile.context_tokens, 262144,
        "the shipped laptop profile is the owner's 256k workload (crates/deploy/src/profile.rs)"
    );
    let bad = Process::new(LELEKA).args(["up", "--bogus"]).output().unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("unknown option"));
}
