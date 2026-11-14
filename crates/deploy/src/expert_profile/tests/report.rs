//! The on/off report of the expert tier and the table the engine receives.

use super::{
    FIXTURE, FileState, PROFILE_ENV, Path, SLOTS_ENV, config, fixture_digest, short_digest, start_environment, temp,
    tier_report, tier_report_with,
};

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
    check_other_states(&dir, &path);
}

fn check_other_states(dir: &Path, path: &Path) {
    // valid file but a configuration written without the switches
    let report = tier_report(&config(dir, true, false), dir);
    assert!(
        !report.on && report.reason.contains("rerun `leleka up`"),
        "{report:?}"
    );
    // explicit opt-out
    let report = tier_report(&config(dir, false, false), dir);
    assert!(
        !report.on && report.opted_out && report.reason.contains("--no-expert-tier"),
        "{report:?}"
    );
    // a replaced file
    std::fs::write(path, b"something else").unwrap();
    let report = tier_report(&config(dir, true, true), dir);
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
