//! The queued-owner and optimized execution options.

use super::{
    INTEGER_WINDOWED_FLAG, OPTIMIZED_FLAG, QUEUED_OWNERS_FLAG, RankedExpertProfileSource, select_execution_flag,
    source_tuple,
};
#[cfg(test)]
use super::{PathBuf, operator_sources_with_inherited};

/// Closed adapter reuses the existing optimized profile parser. Only an actual
/// standalone new flag selects it; tuple operands remain opaque. The legacy
/// parser marker is internal and never changes the process's observed argv.
pub(super) fn operator_queued_owners_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    select_execution_flag(
        args,
        QUEUED_OWNERS_FLAG,
        &[OPTIMIZED_FLAG, INTEGER_WINDOWED_FLAG],
        "duplicate_queued_owners_execution_flag",
        OPTIMIZED_FLAG,
    )
}

/// New selection is read only at tuple boundaries; operands stay opaque. A
/// profile cannot silently activate optimization or replace an old execution.
pub(super) fn operator_optimized_execution(
    args: &[String],
) -> Result<(bool, Option<RankedExpertProfileSource>, Vec<String>), &'static str> {
    let mut selected = false;
    let mut profile = None;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == OPTIMIZED_FLAG {
            if selected {
                return Err("duplicate_optimized_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if args[offset] == INTEGER_WINDOWED_FLAG {
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            take_profile_tuple(source_tuple(args, offset)?, &mut profile, &mut ordinary)?;
            offset += 4;
        }
    }
    if profile.is_some() && !selected {
        return Err("ranked_profile_requires_optimized_execution");
    }
    Ok((selected, profile, ordinary))
}

/// One source tuple: the ranked expert profile, or an ordinary tuple kept for the later parsers.
fn take_profile_tuple(
    tuple: &[String],
    profile: &mut Option<RankedExpertProfileSource>,
    ordinary: &mut Vec<String>,
) -> Result<(), &'static str> {
    if tuple[0] == "--ranked-expert-profile" {
        *profile = Some(ranked_profile(tuple, profile.is_some())?);
    } else {
        ordinary.extend_from_slice(tuple);
    }
    Ok(())
}

/// `--ranked-expert-profile PATH --expert-profile-sha256 HEX64`, given once.
fn ranked_profile(
    tuple: &[String],
    taken: bool,
) -> Result<RankedExpertProfileSource, &'static str> {
    if taken
        || tuple[1].is_empty()
        || tuple[2] != "--expert-profile-sha256"
        || tuple[3].len() != 64
        || !tuple[3]
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("invalid_ranked_expert_profile_arguments");
    }
    Ok(RankedExpertProfileSource {
        path: tuple[1].clone().into(),
        sha256: tuple[3].clone(),
    })
}

// A standalone opt-in is parsed only at a source-tuple boundary. Artifact
/// operands remain opaque and are never scanned or interpreted as switches.
pub(super) fn operator_execution(args: &[String]) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut sources = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == INTEGER_WINDOWED_FLAG {
            if selected {
                return Err("duplicate_experimental_execution_flag");
            }
            selected = true;
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            let tuple = args
                .get(offset..end)
                .ok_or("invalid_operator_source_pairs")?;
            sources.extend_from_slice(tuple);
            offset = end;
        }
    }
    Ok((selected, sources))
}

#[cfg(test)]
mod queued_owner_operator_tests {
    use super::*;

    fn profile_tuple() -> [String; 4] {
        [
            "--ranked-expert-profile",
            "sanitized-profile",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
        ]
        .map(String::from)
    }

    fn mtp_with_marker() -> [String; 4] {
        ["--mtp-pack", QUEUED_OWNERS_FLAG, "--mtp-staging", "private"].map(String::from)
    }

    /// The flag in front of, or behind, the profile and the pack routes to the optimized parser.
    fn assert_selection_feeds_the_optimized_parser(profile: &[String; 4], mtp: &[String; 4]) {
        for args in [
            [QUEUED_OWNERS_FLAG.to_owned()]
                .into_iter()
                .chain(profile.clone())
                .chain(mtp.clone())
                .collect::<Vec<_>>(),
            profile
                .clone()
                .into_iter()
                .chain(mtp.clone())
                .chain([QUEUED_OWNERS_FLAG.to_owned()])
                .collect(),
        ] {
            let (selected, parsed) = operator_queued_owners_execution(&args).unwrap();
            assert!(selected);
            let (optimized, profile, ordinary) = operator_optimized_execution(&parsed).unwrap();
            assert!(optimized);
            assert_eq!(profile.unwrap().path, PathBuf::from("sanitized-profile"));
            assert_eq!(ordinary, *mtp);
        }
    }

    fn assert_other_execution_flags_conflict() {
        for other in [QUEUED_OWNERS_FLAG, OPTIMIZED_FLAG, INTEGER_WINDOWED_FLAG] {
            assert!(
                operator_queued_owners_execution(&[QUEUED_OWNERS_FLAG.into(), other.into()])
                    .is_err()
            );
        }
    }

    fn assert_empty_arguments_select_no_profile() {
        let (_, empty) = operator_queued_owners_execution(&[QUEUED_OWNERS_FLAG.into()]).unwrap();
        let (_, profile, _) = operator_optimized_execution(&empty).unwrap();
        assert!(profile.is_none()); // main refuses this before spawning the owner.
    }

    fn assert_unknown_arguments_stay_ordinary() {
        let unknown = ["--unknown", "x", "--other", "y"].map(String::from);
        let (_, parsed) = operator_queued_owners_execution(&unknown).unwrap();
        let (_, _, ordinary) = operator_optimized_execution(&parsed).unwrap();
        assert!(operator_sources_with_inherited(&ordinary).is_err());
    }

    fn assert_duplicate_profiles_are_refused() {
        let mut duplicated = vec![QUEUED_OWNERS_FLAG.to_owned()];
        duplicated.extend(profile_tuple());
        duplicated.extend(profile_tuple());
        let (_, parsed) = operator_queued_owners_execution(&duplicated).unwrap();
        assert!(operator_optimized_execution(&parsed).is_err());
    }

    #[test]
    fn queued_owner_selection_requires_profile_and_refuses_conflicts_without_scanning_operands() {
        let profile = profile_tuple();
        let mtp = mtp_with_marker();
        let (selected, ordinary) = operator_queued_owners_execution(&mtp).unwrap();
        assert!(!selected);
        assert_eq!(ordinary, mtp);
        assert_selection_feeds_the_optimized_parser(&profile, &mtp);
        assert_other_execution_flags_conflict();
        assert_empty_arguments_select_no_profile();
        assert_unknown_arguments_stay_ordinary();
        assert_duplicate_profiles_are_refused();
    }
}

#[cfg(test)]
mod optimized_operator_tests {
    use super::*;

    const SHA: &str = "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf";

    fn tuple() -> [String; 4] {
        [
            "--ranked-expert-profile",
            "synthetic-profile",
            "--expert-profile-sha256",
            SHA,
        ]
        .map(String::from)
    }

    fn mtp_with_marker() -> [String; 4] {
        ["--mtp-pack", OPTIMIZED_FLAG, "--mtp-staging", "private"].map(String::from)
    }

    fn with_flag(flag: &str, rest: impl IntoIterator<Item = String>) -> Vec<String> {
        [String::from(flag)].into_iter().chain(rest).collect()
    }

    fn assert_the_optimized_profile_is_selected(tuple: &[String; 4], mtp: &[String; 4]) {
        let args = with_flag(OPTIMIZED_FLAG, tuple.clone().into_iter().chain(mtp.clone()));
        let (selected, profile, ordinary) = operator_optimized_execution(&args).unwrap();
        assert!(selected);
        let profile = profile.unwrap();
        assert_eq!(profile.path, PathBuf::from("synthetic-profile"));
        assert_eq!(profile.sha256, SHA);
        assert_eq!(ordinary, *mtp);
    }

    fn assert_repeated_optimized_flags_are_refused(tuple: &[String; 4], mtp: &[String; 4]) {
        let args = with_flag(OPTIMIZED_FLAG, tuple.clone().into_iter().chain(mtp.clone()));
        assert!(
            operator_optimized_execution(&[OPTIMIZED_FLAG.into(), OPTIMIZED_FLAG.into()]).is_err()
        );
        let duplicate = args.iter().chain(tuple).cloned().collect::<Vec<_>>();
        assert!(operator_optimized_execution(&duplicate).is_err());
    }

    fn assert_incomplete_tuples_are_refused(tuple: &[String; 4]) {
        for length in 1..4 {
            let incomplete = with_flag(OPTIMIZED_FLAG, tuple[..length].iter().cloned());
            assert!(operator_optimized_execution(&incomplete).is_err());
        }
    }

    fn assert_wrong_digests_are_refused(tuple: &[String; 4]) {
        for wrong_sha in ["", "G", "0123", &"F".repeat(64)] {
            let mut bad = tuple.clone();
            bad[3] = wrong_sha.into();
            let invalid = with_flag(OPTIMIZED_FLAG, bad);
            assert!(operator_optimized_execution(&invalid).is_err());
        }
    }

    fn assert_old_flag_is_left_alone(mtp: &[String; 4]) {
        let old = with_flag(INTEGER_WINDOWED_FLAG, mtp.clone());
        let (optimized, profile, ordinary) = operator_optimized_execution(&old).unwrap();
        assert!(!optimized);
        assert!(profile.is_none());
        assert_eq!(operator_execution(&ordinary).unwrap(), (true, mtp.to_vec()));
    }

    #[test]
    fn optimized_profile_is_closed_at_tuple_boundaries_and_does_not_select_old_sources() {
        let tuple = tuple();
        let mtp = mtp_with_marker();
        let (selected, profile, ordinary) = operator_optimized_execution(&mtp).unwrap();
        assert!(!selected);
        assert!(profile.is_none());
        assert_eq!(ordinary, mtp);
        assert!(operator_optimized_execution(&tuple).is_err());
        assert_the_optimized_profile_is_selected(&tuple, &mtp);
        assert_repeated_optimized_flags_are_refused(&tuple, &mtp);
        assert_incomplete_tuples_are_refused(&tuple);
        assert_wrong_digests_are_refused(&tuple);
        assert_old_flag_is_left_alone(&mtp);
    }
}
