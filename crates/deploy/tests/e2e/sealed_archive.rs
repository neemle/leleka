//! The sparse memfd profile and `seal-exec`: digests, pins and what is never claimed.

use crate::harness::*;
use leleka_deploy::profile::{KarSource, Profile};
use std::{
    fs,
    process::{Child, Command as Process},
    time::Duration,
};

/// `memfd_extents: ple_only` profile of the test double (the laptop profile with a sealed memfd and an explicit prefix
/// cap).
pub(super) fn sparse_profile() -> Profile {
    let mut profile = Profile::builtin("rtx3080-16g").unwrap();
    profile.kar_source = KarSource::Memfd;
    profile.memfd_extents = leleka_deploy::profile::MemfdExtents::PleOnly;
    profile.memory.prefix_cache_mib = Some("4096".into());
    profile.validate().unwrap();
    profile
}

#[test]
fn a_sparse_memfd_profile_tells_every_engine_the_extents_digest_and_never_claims_the_archive_was_verified()
 {
    let fixture = Fixture::new("sparse");
    fixture.install_fake_binaries(&fixture.dirs.prefix.join("bin"));
    let config = fixture.write_state(sparse_profile());
    let memfd = inheritable_sealed_memfd(&vec![7u8; 100_000]);
    let pin = "ab".repeat(32);
    let expected = expected_extents_digest(&pin);
    let mut supervisor = start_supervisor_with_env(
        &fixture,
        &config,
        Some(std::os::fd::AsRawFd::as_raw_fd(&memfd)),
        &[("LELEKA_KAR_EXTENTS_SHA256", &pin)],
    );
    let ready = fixture.wait_for("ready", Duration::from_secs(120), |s| s["phase"] == "ready");
    assert_eq!(ready["memfd_extents"], "ple_only");
    signal(ready["engine_pid"].as_u64().unwrap(), "KILL");
    fixture.wait_for("engine restart", Duration::from_secs(60), |s| {
        s["phase"] == "ready" && s["engine_restarts"] == 1
    });
    check_both_engines_got_the_digest(&fixture, &expected);
    check_no_archive_stamp_was_recorded(&fixture);
    check_the_digest_is_logged(&fixture, &expected);
    terminate_cleanly(&mut supervisor, &fixture);
}

/// The digest the engines are told: the operator pin while the binary pins none, else the compiled one.
fn expected_extents_digest(pin: &str) -> String {
    let compiled = leleka_model_format::kar::PLE_EXTENTS_SHA256;
    if compiled == [0u8; 32] {
        pin.to_owned()
    } else {
        compiled.iter().map(|b| format!("{b:02x}")).collect()
    }
}

fn terminate_cleanly(supervisor: &mut Child, fixture: &Fixture) {
    signal(u64::from(supervisor.id()), "TERM");
    assert!(
        wait_exit(supervisor, Duration::from_secs(60)).is_some_and(|s| s.success()),
        "{}",
        fixture.logs()
    );
}

fn check_both_engines_got_the_digest(fixture: &Fixture, expected: &str) {
    let calls = fs::read_to_string(fixture.fake_dir().join("calls.log")).unwrap();
    let starts: Vec<&str> = calls
        .lines()
        .filter(|l| l.starts_with("leleka-inference "))
        .collect();
    assert_eq!(starts.len(), 2, "{calls}");
    for (i, line) in starts.iter().enumerate() {
        assert!(
            line.contains(&format!("--kar-sparse-extents-sha256 {expected}")),
            "engine {i}: {line}"
        );
        assert!(line.contains("--kar-archive-fd"), "{line}");
        // the memfd is not the archive: no attestation by a stamp of the archive file, not even for the restarted
        // engine
        assert!(
            !line.contains("--kar-attested-by-stamp"),
            "engine {i}: {line}"
        );
    }
}

fn check_no_archive_stamp_was_recorded(fixture: &Fixture) {
    let paths = fixture.dirs.paths();
    // and no stamp of the archive was recorded from it
    let stamps: Vec<String> = fs::read_dir(paths.stamps())
        .map(|d| {
            d.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    assert!(
        !stamps.iter().any(|name| name.starts_with("kar")),
        "{stamps:?}"
    );
}

fn check_the_digest_is_logged(fixture: &Fixture, expected: &str) {
    let log = fs::read_to_string(fixture.root.join("supervisor.out")).unwrap_or_default()
        + &fixture.logs();
    // (the sparse memfd was EXPERIMENTAL until it became the rtx5090-32g form; the digest line is the contract)
    assert!(log.contains(expected), "{log}");
}

#[test]
fn a_sparse_memfd_profile_starts_on_the_compiled_digest_and_refuses_when_none_is_pinned() {
    let fixture = Fixture::new("sparse-nopin");
    fixture.install_fake_binaries(&fixture.dirs.prefix.join("bin"));
    let config = fixture.write_state(sparse_profile());
    let memfd = inheritable_sealed_memfd(&vec![7u8; 100_000]);
    let mut supervisor = start_supervisor_with_env(
        &fixture,
        &config,
        Some(std::os::fd::AsRawFd::as_raw_fd(&memfd)),
        &[],
    );
    if leleka_model_format::kar::PLE_EXTENTS_SHA256 != [0u8; 32] {
        // the extents digest is pinned in the binary (the release form): no operator pin is needed and the supervisor
        // starts
        fixture.wait_for("ready", Duration::from_secs(120), |s| s["phase"] == "ready");
        terminate_cleanly(&mut supervisor, &fixture);
        return;
    }
    let status =
        wait_exit(&mut supervisor, Duration::from_secs(60)).expect("the supervisor must refuse");
    check_the_refusal_names_the_census(&fixture, status);
    check_no_engine_was_started(&fixture);
}

fn check_the_refusal_names_the_census(fixture: &Fixture, status: std::process::ExitStatus) {
    assert_eq!(status.code(), Some(1));
    let message = fixture.status().unwrap()["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        message.contains("kar_census") && message.contains("--hash-extents"),
        "{message}"
    );
}

fn check_no_engine_was_started(fixture: &Fixture) {
    // no engine was started
    let calls = fs::read_to_string(fixture.fake_dir().join("calls.log")).unwrap_or_default();
    assert_eq!(calls.matches("leleka-inference ").count(), 0, "{calls}");
}

#[test]
fn seal_exec_hands_the_command_a_sealed_memfd_of_the_file_and_refuses_what_it_cannot_seal() {
    let dir = std::env::temp_dir().join(format!("leleka-seal-exec-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join("archive.bin");
    let bytes: Vec<u8> = (0..300_000u32).map(|n| (n % 251) as u8).collect();
    fs::write(&file, &bytes).unwrap();
    check_seal_exec_hands_a_sealed_memfd_of_the_file(&file);
    check_seal_exec_refusals(&file);
    fs::remove_dir_all(&dir).unwrap();
}

fn check_seal_exec_hands_a_sealed_memfd_of_the_file(file: &std::path::Path) {
    let run = |extra: &[&str]| seal_exec_output(file, extra);
    let ok = run(&[
        "--expect-bytes",
        "300000",
        "--",
        "sh",
        "-c",
        "wc -c < /proc/self/fd/{FD}; readlink /proc/self/fd/{FD}; cksum < /proc/self/fd/{FD}",
    ]);
    let out = String::from_utf8_lossy(&ok.stdout);
    assert!(
        ok.status.success(),
        "{}{}",
        out,
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(
        out.contains("300000") && out.contains("/memfd:leleka-sealed-archive"),
        "{out}"
    );
    let want = Process::new("cksum")
        .stdin(fs::File::open(file).unwrap())
        .output()
        .unwrap();
    assert!(
        out.contains(String::from_utf8_lossy(&want.stdout).trim()),
        "the descriptor holds the file byte for byte: {out}"
    );
}

fn seal_exec_output(file: &std::path::Path, extra: &[&str]) -> std::process::Output {
    Process::new(LELEKA)
        .args(["seal-exec", "--file"])
        .arg(file)
        .args(extra)
        .output()
        .unwrap()
}

fn check_seal_exec_refusals(file: &std::path::Path) {
    let run = |extra: &[&str]| seal_exec_output(file, extra);
    // a wrong length, a missing command and the sparse form without its length are refused (exit 2), nothing is run
    for extra in [
        vec!["--expect-bytes", "1", "--", "true"],
        vec!["--expect-bytes", "300000"],
        vec!["--sparse-ple", "--", "true"],
    ] {
        let refused = run(&extra);
        assert_eq!(
            refused.status.code(),
            Some(2),
            "{extra:?}: {}",
            String::from_utf8_lossy(&refused.stderr)
        );
    }
    // a file that is not a KAR archive cannot be sealed sparse
    let sparse = run(&["--sparse-ple", "--expect-bytes", "300000", "--", "true"]);
    assert_eq!(sparse.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&sparse.stderr).contains("not a valid KAR archive"),
        "{}",
        String::from_utf8_lossy(&sparse.stderr)
    );
}
