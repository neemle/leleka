//! The expert-tier report and the engine's start environment.

use super::{
    BTreeMap, FileState, PROFILE_ENV, Path, RunConfig, SLOTS_ENV, TierReport, expected_digest, short_digest,
    tier_report,
};

/// [`tier_report`] with the file's state supplied by the caller (`shown` is the path to print; `state` is only called
/// when needed).
pub fn tier_report_with(
    config: &RunConfig,
    shown: &str,
    state: impl FnOnce() -> FileState,
) -> TierReport {
    let expected = expected_digest(&config.profile).to_owned();
    if config.profile.expert_profile.is_none() {
        return TierReport {
            expected_sha256: None,
            ..tier_off(
                &expected,
                format!("profile {} names no expert profile", config.profile.name),
                (false, None, None),
            )
        };
    }
    let shown = shown.to_owned();
    if !config.expert_tier {
        return tier_off(
            &expected,
            "--no-expert-tier was given to `leleka up` (explicit opt-out)".into(),
            (true, Some(shown), None),
        );
    }
    report_for_state(config, shown, expected, state())
}

/// A report for a tier that is off. `found`: whether the operator opted out, the path shown and the digest found.
fn tier_off(
    expected: &str,
    reason: String,
    found: (bool, Option<String>, Option<String>),
) -> TierReport {
    let (opted_out, path, sha256) = found;
    TierReport {
        on: false,
        opted_out,
        path,
        sha256,
        expected_sha256: Some(expected.to_owned()),
        reason,
    }
}

/// The report of a tier that is configured and not opted out, from the state of its table.
fn report_for_state(
    config: &RunConfig,
    shown: String,
    expected: String,
    state: FileState,
) -> TierReport {
    match state {
        FileState::Absent => tier_off(
            &expected,
            format!(
                "{shown} is missing; run `leleka up` (it installs the pinned table) or pass --expert-profile-file PATH"
            ),
            (false, Some(shown), None),
        ),
        FileState::WrongDigest { actual } => tier_off(
            &expected,
            format!(
                "{shown} has sha256 {actual}, not the pinned {}; it is not used",
                short_digest(&expected)
            ),
            (false, Some(shown), Some(actual)),
        ),
        FileState::Valid => valid_table_report(config, shown, expected),
    }
}

fn valid_table_report(config: &RunConfig, shown: String, expected: String) -> TierReport {
    if config.engine_env.contains_key(PROFILE_ENV) {
        return TierReport {
            on: true,
            opted_out: false,
            path: Some(shown),
            sha256: Some(expected.clone()),
            expected_sha256: Some(expected),
            reason: String::new(),
        };
    }
    tier_off(
        &expected,
        "the file is valid but leleka.json was written without it; rerun `leleka up`".into(),
        (false, Some(shown), Some(expected.clone())),
    )
}

/// The engine environment for a start, and the tier report it was built from: the configured environment minus the
/// expert-tier switches when the table is not valid. `up` only sets them for a verified file; this keeps the engine
/// from reading a file that went missing or changed since, and the report is what the supervisor logs.
pub fn start_environment(
    config: &RunConfig,
    assets: &Path,
) -> (BTreeMap<String, String>, TierReport) {
    let mut env = config.engine_environment();
    let report = tier_report(config, assets);
    if !report.on {
        env.remove(PROFILE_ENV);
        env.remove(SLOTS_ENV);
    }
    (env, report)
}
