//! The queued-owner and optimized execution options.

use super::*;

/// Closed adapter reuses the existing optimized profile parser. Only an actual
/// standalone new flag selects it; tuple operands remain opaque. The legacy
/// parser marker is internal and never changes the process's observed argv.
pub(super) fn operator_queued_owners_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == QUEUED_OWNERS_FLAG {
            if selected {
                return Err("duplicate_queued_owners_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if args[offset] == OPTIMIZED_FLAG || args[offset] == INTEGER_WINDOWED_FLAG {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            let tuple = args
                .get(offset..end)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(tuple);
            offset = end;
        }
    }
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        // Reuse only the closed old profile grammar; startup still selects the
        // new constructor from selected and requires a real profile below.
        ordinary.push(OPTIMIZED_FLAG.into());
    }
    Ok((selected, ordinary))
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
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            let tuple = args
                .get(offset..end)
                .ok_or("invalid_operator_source_pairs")?;
            if tuple[0] == "--ranked-expert-profile" {
                if profile.is_some()
                    || tuple[1].is_empty()
                    || tuple[2] != "--expert-profile-sha256"
                    || tuple[3].len() != 64
                    || !tuple[3]
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err("invalid_ranked_expert_profile_arguments");
                }
                profile = Some(RankedExpertProfileSource {
                    path: tuple[1].clone().into(),
                    sha256: tuple[3].clone(),
                });
            } else {
                ordinary.extend_from_slice(tuple);
            }
            offset = end;
        }
    }
    if profile.is_some() && !selected {
        return Err("ranked_profile_requires_optimized_execution");
    }
    Ok((selected, profile, ordinary))
}

/// A standalone opt-in is parsed only at a source-tuple boundary. Artifact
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

    #[test]
    fn queued_owner_selection_requires_profile_and_refuses_conflicts_without_scanning_operands() {
        let profile = [
            "--ranked-expert-profile",
            "sanitized-profile",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
        ]
        .map(String::from);
        let mtp = ["--mtp-pack", QUEUED_OWNERS_FLAG, "--mtp-staging", "private"].map(String::from);
        let (selected, ordinary) = operator_queued_owners_execution(&mtp).unwrap();
        assert!(!selected);
        assert_eq!(ordinary, mtp);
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
            assert_eq!(ordinary, mtp);
        }
        for other in [QUEUED_OWNERS_FLAG, OPTIMIZED_FLAG, INTEGER_WINDOWED_FLAG] {
            assert!(
                operator_queued_owners_execution(&[QUEUED_OWNERS_FLAG.into(), other.into()])
                    .is_err()
            );
        }
        let (_, empty) = operator_queued_owners_execution(&[QUEUED_OWNERS_FLAG.into()]).unwrap();
        let (_, profile, _) = operator_optimized_execution(&empty).unwrap();
        assert!(profile.is_none()); // main refuses this before spawning the owner.
        let unknown = ["--unknown", "x", "--other", "y"].map(String::from);
        let (_, parsed) = operator_queued_owners_execution(&unknown).unwrap();
        let (_, _, ordinary) = operator_optimized_execution(&parsed).unwrap();
        assert!(operator_sources_with_inherited(&ordinary).is_err());
        let mut duplicated = vec![QUEUED_OWNERS_FLAG.to_owned()];
        duplicated.extend(profile_tuple());
        duplicated.extend(profile_tuple());
        let (_, parsed) = operator_queued_owners_execution(&duplicated).unwrap();
        assert!(operator_optimized_execution(&parsed).is_err());
    }

    fn profile_tuple() -> [String; 4] {
        [
            "--ranked-expert-profile",
            "sanitized-profile",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
        ]
        .map(String::from)
    }
}

#[cfg(test)]
mod optimized_operator_tests {
    use super::*;
    #[test]
    fn optimized_profile_is_closed_at_tuple_boundaries_and_does_not_select_old_sources() {
        let sha = "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf";
        let tuple = [
            "--ranked-expert-profile",
            "synthetic-profile",
            "--expert-profile-sha256",
            sha,
        ]
        .map(String::from);
        let mtp = ["--mtp-pack", OPTIMIZED_FLAG, "--mtp-staging", "private"].map(String::from);
        let (selected, profile, ordinary) = operator_optimized_execution(&mtp).unwrap();
        assert!(!selected);
        assert!(profile.is_none());
        assert_eq!(ordinary, mtp);
        assert!(operator_optimized_execution(&tuple).is_err());
        let args = [String::from(OPTIMIZED_FLAG)]
            .into_iter()
            .chain(tuple.clone())
            .chain(mtp.clone())
            .collect::<Vec<_>>();
        let (selected, profile, ordinary) = operator_optimized_execution(&args).unwrap();
        assert!(selected);
        let profile = profile.unwrap();
        assert_eq!(profile.path, PathBuf::from("synthetic-profile"));
        assert_eq!(profile.sha256, sha);
        assert_eq!(ordinary, mtp);
        assert!(
            operator_optimized_execution(&[OPTIMIZED_FLAG.into(), OPTIMIZED_FLAG.into()]).is_err()
        );
        let duplicate = args.iter().chain(&tuple).cloned().collect::<Vec<_>>();
        assert!(operator_optimized_execution(&duplicate).is_err());
        for length in 1..4 {
            let incomplete = [String::from(OPTIMIZED_FLAG)]
                .into_iter()
                .chain(tuple[..length].iter().cloned())
                .collect::<Vec<_>>();
            assert!(operator_optimized_execution(&incomplete).is_err());
        }
        for wrong_sha in ["", "G", "0123", &"F".repeat(64)] {
            let mut bad = tuple.clone();
            bad[3] = wrong_sha.into();
            let invalid = [String::from(OPTIMIZED_FLAG)]
                .into_iter()
                .chain(bad)
                .collect::<Vec<_>>();
            assert!(operator_optimized_execution(&invalid).is_err());
        }
        let old = [String::from(INTEGER_WINDOWED_FLAG)]
            .into_iter()
            .chain(mtp.clone())
            .collect::<Vec<_>>();
        let (optimized, profile, ordinary) = operator_optimized_execution(&old).unwrap();
        assert!(!optimized);
        assert!(profile.is_none());
        assert_eq!(operator_execution(&ordinary).unwrap(), (true, mtp.to_vec()));
    }
}
