//! Moved out of the parent module by STRA-338: fn tier_report_with, fn start_environment.

#[allow(unused_imports)]
use super::*;

/// [`tier_report`] with the file's state supplied by the caller (`shown` is the path to print; `state` is only called when needed).
pub fn tier_report_with(
    config: &RunConfig,
    shown: &str,
    state: impl FnOnce() -> FileState,
) -> TierReport {
    let profile = &config.profile;
    let expected = expected_digest(profile).to_owned();
    let off = |reason: String, opted_out: bool, path: Option<String>, sha256: Option<String>| {
        TierReport {
            on: false,
            opted_out,
            path,
            sha256,
            expected_sha256: Some(expected.clone()),
            reason,
        }
    };
    if profile.expert_profile.is_none() {
        return TierReport {
            expected_sha256: None,
            ..off(
                format!("profile {} names no expert profile", profile.name),
                false,
                None,
                None,
            )
        };
    }
    let shown = shown.to_owned();
    if !config.expert_tier {
        return off(
            "--no-expert-tier was given to `leleka up` (explicit opt-out)".into(),
            true,
            Some(shown),
            None,
        );
    }
    match state() {
        FileState::Absent => off(
            format!(
                "{shown} is missing; run `leleka up` (it installs the pinned table) or pass --expert-profile-file PATH"
            ),
            false,
            Some(shown),
            None,
        ),
        FileState::WrongDigest { actual } => off(
            format!(
                "{shown} has sha256 {actual}, not the pinned {}; it is not used",
                short_digest(&expected)
            ),
            false,
            Some(shown),
            Some(actual),
        ),
        FileState::Valid => {
            if config.engine_env.contains_key(PROFILE_ENV) {
                TierReport {
                    on: true,
                    opted_out: false,
                    path: Some(shown),
                    sha256: Some(expected.clone()),
                    expected_sha256: Some(expected),
                    reason: String::new(),
                }
            } else {
                off(
                    "the file is valid but leleka.json was written without it; rerun `leleka up`"
                        .into(),
                    false,
                    Some(shown),
                    Some(expected.clone()),
                )
            }
        }
    }
}

/// The engine environment for a start, and the tier report it was built from: the configured environment minus the
/// expert-tier switches when the table is not valid. `up` only sets them for a verified file; this keeps the engine from
/// reading a file that went missing or changed since, and the report is what the supervisor logs.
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
