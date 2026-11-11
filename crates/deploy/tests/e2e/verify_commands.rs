//! `leleka verify` (quick and full) and the exit code of a broken configuration.

use crate::harness::*;
use leleka_deploy::{
    config::{GATEWAY_TOKEN_ENV, RUNTIME_TOKEN_ENV},
    profile::{KarSource, Profile},
};
use std::{fs, process::Command as Process, time::Duration};

#[test]
fn verify_quick_reports_the_health_of_the_installation_without_reading_the_model() {
    let fixture = Fixture::new("quick");
    fixture.install_fake_binaries(&fixture.dirs.prefix.join("bin"));
    fs::create_dir_all(fixture.fake_dir()).unwrap();
    let config = fixture.write_state(file_profile());
    create_unstamped_model_files(&fixture);
    let quick = || quick_verify(&fixture);
    // Not running: the files are there (unstamped, a note), the service is not (a problem).
    let before = quick();
    let text = String::from_utf8_lossy(&before.stdout).into_owned();
    assert_eq!(before.status.code(), Some(1), "{text}");
    assert!(
        text.contains("not stamped")
            && text.contains("PROBLEM: the API does not answer")
            && text.contains("health: NOT OK"),
        "{text}"
    );
    check_the_running_service_is_healthy(&fixture, &config);
}

fn check_the_running_service_is_healthy(fixture: &Fixture, config: &std::path::Path) {
    let quick = || quick_verify(fixture);
    // Running: healthy.
    let mut supervisor = start_supervisor(fixture, config, None);
    fixture.wait_for("ready", Duration::from_secs(60), |s| s["phase"] == "ready");
    let after = quick();
    let text = String::from_utf8_lossy(&after.stdout).into_owned();
    assert_eq!(after.status.code(), Some(0), "{text}");
    assert!(
        text.contains("health: OK")
            && text.contains("API answers /ready: yes")
            && text.contains("engine restarts 0 in total"),
        "{text}"
    );
    check_status_shows_the_same_facts(fixture);
    signal(u64::from(supervisor.id()), "TERM");
    assert!(
        wait_exit(&mut supervisor, Duration::from_secs(60))
            .unwrap()
            .success()
    );
}

/// Sparse stand-ins for the two shards and the archive, of the pinned lengths and without stamps.
fn create_unstamped_model_files(fixture: &Fixture) {
    let paths = fixture.dirs.paths();
    fs::create_dir_all(paths.shard(0).parent().unwrap()).unwrap();
    for (index, size) in [(0usize, 54_817_524_224u64), (1, 28_800_138_432)] {
        fs::File::create(paths.shard(index))
            .unwrap()
            .set_len(size)
            .unwrap();
    }
    fs::File::create(paths.kar())
        .unwrap()
        .set_len(55_295_529_472)
        .unwrap();
}

fn quick_verify(fixture: &Fixture) -> std::process::Output {
    Process::new(LELEKA)
        .args(["verify", "--quick", "--state-dir"])
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--assets")
        .arg(&fixture.dirs.assets)
        .output()
        .unwrap()
}

/// `leleka status` shows the same supervisor facts.
fn check_status_shows_the_same_facts(fixture: &Fixture) {
    let status = Process::new(LELEKA)
        .args(["status", "--state-dir"])
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--assets")
        .arg(&fixture.dirs.assets)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&status.stdout).into_owned();
    assert!(
        text.contains("supervisor: phase ready") && text.contains("health: "),
        "{text}"
    );
}

#[test]
fn verify_runs_the_engine_in_full_rehash_mode_and_reports_a_failure() {
    let fixture = Fixture::new("verify");
    fixture.install_fake_binaries(&fixture.dirs.prefix.join("bin"));
    let mut profile = Profile::builtin("rtx3080-16g").unwrap();
    profile.kar_source = KarSource::File;
    fixture.write_state(profile);
    let output = full_verify(&fixture);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    check_the_engine_got_the_rehash_switches(&fixture);
    fs::write(fixture.fake_dir().join("fail-verify"), "").unwrap();
    let output = full_verify(&fixture);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("verification FAILED"));
}

fn full_verify(fixture: &Fixture) -> std::process::Output {
    Process::new(LELEKA)
        .arg("verify")
        .arg("--state-dir")
        .arg(&fixture.dirs.state)
        .arg("--prefix")
        .arg(&fixture.dirs.prefix)
        .arg("--assets")
        .arg(&fixture.dirs.assets)
        .output()
        .unwrap()
}

fn check_the_engine_got_the_rehash_switches(fixture: &Fixture) {
    let calls = fs::read_to_string(fixture.fake_dir().join("calls.log")).unwrap();
    let line = calls
        .lines()
        .find(|l| l.starts_with("leleka-inference "))
        .unwrap();
    assert!(
        line.contains("--verify-only")
            && line.contains("--verify-rehash")
            && line.contains("--verify-stamps"),
        "{line}"
    );
    // The file profile hands the archive to the engine (which stamps it itself) and no serving switches.
    assert!(
        line.contains("--kar-archive-file") && !line.contains("--backend-mode"),
        "{line}"
    );
    assert!(fixture.dirs.paths().engine_stamps().is_dir());
}

#[test]
fn a_broken_configuration_is_exit_code_two_with_a_clear_message() {
    let fixture = Fixture::new("badconfig");
    fs::create_dir_all(&fixture.root).unwrap();
    let missing = fixture.root.join("nope.json");
    let output = Process::new(LELEKA)
        .arg("run")
        .arg("--config")
        .arg(&missing)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(text.contains("run `leleka up` first"), "{text}");
    check_weak_tokens_are_refused_before_anything_starts(&fixture);
}

fn check_weak_tokens_are_refused_before_anything_starts(fixture: &Fixture) {
    fixture.install_fake_binaries(&fixture.dirs.prefix.join("bin"));
    let mut profile = Profile::builtin("rtx3080-16g").unwrap();
    profile.kar_source = KarSource::File;
    let config = fixture.write_state(profile);
    fs::write(
        fixture.dirs.paths().env_file(),
        format!("{RUNTIME_TOKEN_ENV}=short\n{GATEWAY_TOKEN_ENV}=short\n"),
    )
    .unwrap();
    let output = Process::new(LELEKA)
        .arg("run")
        .arg("--config")
        .arg(&config)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("32..4096 printable ASCII"));
}
