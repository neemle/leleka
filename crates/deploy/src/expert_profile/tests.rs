//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use std::cell::RefCell;

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "leleka-expert-profile-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A small stand-in for the table; the real digest is pinned, tests pin the digest of this fixture instead.
const FIXTURE: &[u8] = b"STRP\x01\x00\x00\x00 a small fixture, not a routing table";

fn fixture_digest() -> String {
    sha256_hex(FIXTURE)
}

#[test]
fn the_pinned_numbers_are_consistent() {
    assert_eq!(PINNED_SHA256.len(), 64);
    assert_eq!(PINNED_BYTES, 24 + 4 * 24_576 + 4 * 48 * 512);
    assert!(SOURCES.iter().all(|url| url.starts_with("https://")));
    assert!(SOURCES[0].contains(UPSTREAM_COMMIT) && SOURCES[1].contains(UPSTREAM_COMMIT));
    assert_eq!(short_digest(PINNED_SHA256), "8f59b4aa...388975baf");
    assert_eq!(crate::plan::EXPERT_PROFILE_SHA256, PINNED_SHA256);
}

#[test]
fn a_file_is_absent_valid_or_wrong() {
    let dir = temp("state");
    let path = dir.join("p.bin");
    assert_eq!(file_state(&path, &fixture_digest()), FileState::Absent);
    std::fs::write(&path, FIXTURE).unwrap();
    assert_eq!(file_state(&path, &fixture_digest()), FileState::Valid);
    assert!(
        matches!(file_state(&path, PINNED_SHA256), FileState::WrongDigest { actual } if actual == fixture_digest())
    );
    std::fs::write(&path, vec![0u8; (MAX_BYTES + 5) as usize]).unwrap();
    assert!(matches!(
        file_state(&path, PINNED_SHA256),
        FileState::WrongDigest { .. }
    ));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_embedded_table_is_the_pinned_upstream_file() {
    assert_eq!(EMBEDDED.len() as u64, PINNED_BYTES);
    assert_eq!(sha256_hex(EMBEDDED), PINNED_SHA256);
    assert_eq!(&EMBEDDED[..4], b"STRP");
    assert!(embedded_for(PINNED_SHA256).is_some());
    assert!(embedded_for(&fixture_digest()).is_none());
}

#[test]
fn the_embedded_table_is_installed_offline_before_any_download() {
    let dir = temp("embedded");
    let dest = dir.join("data").join("expert-profile.bin");
    let mut never = |_: &str, _: &Path| -> Result<(), String> {
        panic!("offline: the embedded table must be used before any download")
    };
    let request = Request {
        dest: &dest,
        expected: PINNED_SHA256,
        local: None,
        embedded: embedded_for(PINNED_SHA256),
        sources: &SOURCES,
    };
    assert_eq!(
        provision(&request, &mut never).unwrap(),
        Outcome::Installed {
            origin: EMBEDDED_ORIGIN.into(),
            moved_aside: None
        }
    );
    assert_eq!(file_state(&dest, PINNED_SHA256), FileState::Valid);
    assert!(!with_suffix(&dest, ".part").exists());
    assert_eq!(
        provision(&request, &mut never).unwrap(),
        Outcome::AlreadyPresent
    );
    // an explicit file wins over the embedded table
    let other = dir.join("other.bin");
    std::fs::write(&other, EMBEDDED).unwrap();
    let second = dir.join("second").join("p.bin");
    let outcome = provision(
        &Request {
            dest: &second,
            local: Some(&other),
            ..request
        },
        &mut never,
    )
    .unwrap();
    assert!(
        matches!(outcome, Outcome::Installed { origin, .. } if origin.ends_with("other.bin"))
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_embedded_table_that_fails_its_digest_falls_back_to_the_download() {
    let dir = temp("embedded-bad");
    let dest = dir.join("expert-profile.bin");
    let digest = fixture_digest();
    let mut fetch =
        |_: &str, part: &Path| std::fs::write(part, FIXTURE).map_err(|e| e.to_string());
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: Some(b"corrupted copy"),
        sources: &["https://one.test/p.bin"],
    };
    assert_eq!(
        provision(&request, &mut fetch).unwrap(),
        Outcome::Installed {
            origin: "https://one.test/p.bin".into(),
            moved_aside: None
        }
    );
    // ... and without a source the failure names the embedded table
    let _ = std::fs::remove_file(&dest);
    let error = provision(
        &Request {
            sources: &[],
            ..request
        },
        &mut fetch,
    )
    .unwrap_err();
    assert!(
        error.contains("embedded") && error.contains("is not the expected"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_download_is_verified_then_installed_and_a_present_file_is_left_alone() {
    let dir = temp("download");
    let dest = dir.join("data").join("expert-profile.bin");
    let calls = RefCell::new(Vec::new());
    let mut fetch = |url: &str, part: &Path| {
        calls.borrow_mut().push(url.to_owned());
        std::fs::write(part, FIXTURE).map_err(|e| e.to_string())
    };
    let digest = fixture_digest();
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: None,
        sources: &["https://one.test/p.bin", "https://two.test/p.bin"],
    };
    let outcome = provision(&request, &mut fetch).unwrap();
    assert_eq!(
        outcome,
        Outcome::Installed {
            origin: "https://one.test/p.bin".into(),
            moved_aside: None
        }
    );
    assert_eq!(std::fs::read(&dest).unwrap(), FIXTURE);
    assert!(
        !with_suffix(&dest, ".part").exists(),
        "the staging file is gone"
    );
    // Second run: nothing is fetched.
    assert_eq!(
        provision(&request, &mut fetch).unwrap(),
        Outcome::AlreadyPresent
    );
    assert_eq!(calls.borrow().len(), 1);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_digest_mismatch_fails_closed_and_installs_nothing() {
    let dir = temp("mismatch");
    let dest = dir.join("expert-profile.bin");
    let mut fetch = |_: &str, part: &Path| {
        std::fs::write(part, b"an error page, not the table").map_err(|e| e.to_string())
    };
    let digest = fixture_digest();
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: None,
        sources: &["https://one.test/p.bin", "https://two.test/p.bin"],
    };
    let error = provision(&request, &mut fetch).unwrap_err();
    assert!(
        error.contains("one.test")
            && error.contains("two.test")
            && error.contains("is not the expected"),
        "{error}"
    );
    assert!(
        error.contains("--expert-profile-file") && error.contains("--no-expert-tier"),
        "{error}"
    );
    assert!(!dest.exists() && !with_suffix(&dest, ".part").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_next_source_is_tried_when_one_fails() {
    let dir = temp("fallback");
    let dest = dir.join("expert-profile.bin");
    let mut fetch = |url: &str, part: &Path| {
        if url.contains("down") {
            Err("curl exited with 22".to_owned())
        } else {
            std::fs::write(part, FIXTURE).map_err(|e| e.to_string())
        }
    };
    let digest = fixture_digest();
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: None,
        sources: &["https://down.test/p.bin", "https://up.test/p.bin"],
    };
    assert_eq!(
        provision(&request, &mut fetch).unwrap(),
        Outcome::Installed {
            origin: "https://up.test/p.bin".into(),
            moved_aside: None
        }
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_local_file_is_installed_offline_and_a_wrong_one_is_refused() {
    let dir = temp("local");
    let dest = dir.join("data").join("expert-profile.bin");
    let good = dir.join("good.bin");
    let bad = dir.join("bad.bin");
    std::fs::write(&good, FIXTURE).unwrap();
    std::fs::write(&bad, b"my own learned table").unwrap();
    let digest = fixture_digest();
    let mut never = |_: &str, _: &Path| -> Result<(), String> {
        panic!("offline: no download may be attempted")
    };
    let refused = provision(
        &Request {
            dest: &dest,
            expected: &digest,
            local: Some(&bad),
            embedded: None,
            sources: &["https://x.test/p"],
        },
        &mut never,
    )
    .unwrap_err();
    assert!(
        refused.contains("only the pinned upstream table"),
        "{refused}"
    );
    assert!(!dest.exists());
    let outcome = provision(
        &Request {
            dest: &dest,
            expected: &digest,
            local: Some(&good),
            embedded: None,
            sources: &["https://x.test/p"],
        },
        &mut never,
    )
    .unwrap();
    assert!(matches!(
        outcome,
        Outcome::Installed {
            moved_aside: None,
            ..
        }
    ));
    assert_eq!(std::fs::read(&dest).unwrap(), FIXTURE);
    let missing = provision(
        &Request {
            dest: &dir.join("other.bin"),
            expected: &digest,
            local: Some(&dir.join("nope.bin")),
            embedded: None,
            sources: &[],
        },
        &mut never,
    )
    .unwrap_err();
    assert!(missing.contains("--expert-profile-file"), "{missing}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_wrong_file_in_the_way_is_moved_aside_never_deleted() {
    let dir = temp("aside");
    let dest = dir.join("expert-profile.bin");
    std::fs::write(&dest, b"learned by hand").unwrap();
    let mut fetch =
        |_: &str, part: &Path| std::fs::write(part, FIXTURE).map_err(|e| e.to_string());
    let digest = fixture_digest();
    let outcome = provision(
        &Request {
            dest: &dest,
            expected: &digest,
            local: None,
            embedded: None,
            sources: &["https://one.test/p.bin"],
        },
        &mut fetch,
    )
    .unwrap();
    let Outcome::Installed {
        moved_aside: Some(aside),
        ..
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert_eq!(std::fs::read(&aside).unwrap(), b"learned by hand");
    assert_eq!(std::fs::read(&dest).unwrap(), FIXTURE);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_custom_digest_without_sources_asks_for_the_file() {
    let dir = temp("custom");
    let mut fetch = |_: &str, _: &Path| -> Result<(), String> { panic!("no sources") };
    let error = provision(
        &Request {
            dest: &dir.join("p.bin"),
            expected: &fixture_digest(),
            local: None,
            embedded: None,
            sources: &[],
        },
        &mut fetch,
    )
    .unwrap_err();
    assert!(error.contains("no download source"), "{error}");
    let _ = std::fs::remove_dir_all(dir);
}

fn config(assets: &Path, expert_tier: bool, with_env: bool) -> RunConfig {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.expert_profile_sha256 = Some(fixture_digest());
    let dirs = crate::layout::Dirs {
        prefix: assets.join("p"),
        state: assets.join("s"),
        assets: assets.to_path_buf(),
    };
    let ports = crate::config::Ports {
        api: "127.0.0.1:8081".into(),
        engine: "127.0.0.1:18766".into(),
        daemon: "127.0.0.1:18080".into(),
    };
    let mut env = BTreeMap::new();
    if with_env {
        env.insert(
            PROFILE_ENV.to_owned(),
            assets.join("data/expert-profile.bin").display().to_string(),
        );
        env.insert(SLOTS_ENV.to_owned(), "auto".to_owned());
    }
    let mut config = RunConfig::new(&dirs, ports, 0, profile, env);
    config.expert_tier = expert_tier;
    config
}

#[test]
fn the_report_says_on_with_the_digest_or_off_with_the_reason() {
    let dir = temp("report");
    let path = dir.join("data").join("expert-profile.bin");
    // missing
    let report = tier_report(&config(&dir, true, true), &dir);
    assert!(
        !report.on && !report.opted_out && report.reason.contains("is missing"),
        "{report:?}"
    );
    assert!(
        report.line().starts_with("WARNING expert tier OFF"),
        "{}",
        report.line()
    );
    // present and valid
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, FIXTURE).unwrap();
    let report = tier_report(&config(&dir, true, true), &dir);
    assert!(report.on, "{report:?}");
    assert!(
        report.line().starts_with("expert tier ON")
            && report.line().contains(&short_digest(&fixture_digest())),
        "{}",
        report.line()
    );
    // valid file but a configuration written without the switches
    let report = tier_report(&config(&dir, true, false), &dir);
    assert!(
        !report.on && report.reason.contains("rerun `leleka up`"),
        "{report:?}"
    );
    // explicit opt-out
    let report = tier_report(&config(&dir, false, false), &dir);
    assert!(
        !report.on && report.opted_out && report.reason.contains("--no-expert-tier"),
        "{report:?}"
    );
    // a replaced file
    std::fs::write(&path, b"something else").unwrap();
    let report = tier_report(&config(&dir, true, true), &dir);
    assert!(
        !report.on && report.reason.contains("not the pinned") && report.sha256.is_some(),
        "{report:?}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_digest_observed_elsewhere_gives_the_same_report() {
    let dir = temp("bridge");
    let cfg = config(&dir, true, true);
    let shown = "/home/me/leleka/data/expert-profile.bin";
    let digest = fixture_digest();
    assert!(
        tier_report_with(&cfg, shown, || FileState::from_digest(
            Some(&digest),
            &digest
        ))
        .on
    );
    let missing = tier_report_with(&cfg, shown, || FileState::from_digest(None, &digest));
    assert!(!missing.on && missing.reason.contains(shown), "{missing:?}");
    let wrong = tier_report_with(&cfg, shown, || {
        FileState::from_digest(Some("00ff"), &digest)
    });
    assert!(!wrong.on && wrong.sha256.as_deref() == Some("00ff"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_profile_without_a_tier_reports_off_and_the_engine_never_gets_a_bad_table() {
    let dir = temp("env");
    let mut no_tier = config(&dir, true, true);
    no_tier.profile.expert_profile = None;
    assert!(!tier_report(&no_tier, &dir).on);
    // valid file: the switches pass through
    let path = dir.join("data").join("expert-profile.bin");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, FIXTURE).unwrap();
    let cfg = config(&dir, true, true);
    let (env, report) = start_environment(&cfg, &dir);
    assert!(env.contains_key(PROFILE_ENV) && report.on);
    // the file changed since `up`: the switches are dropped
    std::fs::write(&path, b"changed").unwrap();
    let (env, report) = start_environment(&cfg, &dir);
    assert!(!report.on && !env.contains_key(PROFILE_ENV) && !env.contains_key(SLOTS_ENV));
    let _ = std::fs::remove_dir_all(dir);
}

/// Live check of the pinned sources (needs network and curl): `cargo test -p leleka-deploy -- --ignored pinned_sources`.
#[test]
#[ignore = "network"]
fn pinned_sources_serve_the_pinned_table() {
    let dir = temp("live");
    for url in SOURCES.iter().take(2) {
        let out = dir.join("p.bin");
        let status = std::process::Command::new("curl")
            .args(["-fsSL", "--proto", "=https", "--max-time", "60", "-o"])
            .arg(&out)
            .arg(url)
            .status()
            .unwrap();
        assert!(status.success(), "{url}");
        assert_eq!(file_state(&out, PINNED_SHA256), FileState::Valid, "{url}");
        assert_eq!(std::fs::metadata(&out).unwrap().len(), PINNED_BYTES);
    }
    let _ = std::fs::remove_dir_all(dir);
}
