//! The operator source pairs (KAR archive, MTP pack) and their inherited forms.

use super::*;

pub(super) type OperatorSource = Option<(PathBuf, PathBuf)>;

#[derive(Debug, PartialEq)]
pub(super) struct OperatorSources {
    pub(super) kar: OperatorSource,
    pub(super) mtp: OperatorSource,
    pub(super) inherited: Option<(u32, PathBuf)>,
    /// `--kar-archive-file PATH --kar-provenance PATH`: the archive as a read-only regular file.
    pub(super) kar_file: Option<(PathBuf, PathBuf)>,
}

pub(super) fn operator_sources_with_inherited(
    args: &[String],
) -> Result<OperatorSources, &'static str> {
    if !args.len().is_multiple_of(4) {
        return Err("invalid_operator_source_pairs");
    }
    let mut inherited = None;
    let mut kar_file = None;
    let mut ordinary = Vec::with_capacity(args.len());
    for pair in args.as_chunks::<4>().0 {
        if pair[0] == "--kar-archive-file" {
            if kar_file.is_some()
                || pair[2] != "--kar-provenance"
                || pair[1].is_empty()
                || pair[3].is_empty()
            {
                return Err("invalid_kar_archive_file_arguments");
            }
            kar_file = Some((PathBuf::from(&pair[1]), PathBuf::from(&pair[3])));
        } else if pair[0] == "--kar-archive-fd" {
            if inherited.is_some()
                || pair[2] != "--kar-provenance"
                || pair[1].is_empty()
                || !pair[1].bytes().all(|b| b.is_ascii_digit())
                || pair[3].is_empty()
            {
                return Err("invalid_inherited_kar_arguments");
            }
            let fd: u32 = pair[1]
                .parse()
                .map_err(|_| "invalid_inherited_kar_arguments")?;
            if !(3..=1_048_576).contains(&fd) {
                return Err("invalid_inherited_kar_arguments");
            }
            inherited = Some((fd, PathBuf::from(&pair[3])));
        } else {
            ordinary.extend_from_slice(pair);
        }
    }
    let (kar, mtp) = operator_sources(&ordinary)?;
    if (kar.is_some() as u8) + (inherited.is_some() as u8) + (kar_file.is_some() as u8) > 1 {
        return Err("conflicting_kar_sources");
    }
    Ok(OperatorSources {
        kar,
        mtp,
        inherited,
        kar_file,
    })
}

pub(super) fn operator_sources(
    args: &[String],
) -> Result<(OperatorSource, OperatorSource), &'static str> {
    let mut kar = None;
    let mut mtp = None;
    if !args.len().is_multiple_of(4) {
        return Err("invalid_operator_source_pairs");
    }
    for pair in args.as_chunks::<4>().0 {
        match pair[0].as_str() {
            "--kar-archive" if kar.is_none() => kar = kar_source(pair)?,
            "--mtp-pack"
                if mtp.is_none()
                    && pair[2] == "--mtp-staging"
                    && !pair[1].is_empty()
                    && !pair[3].is_empty() =>
            {
                mtp = Some((PathBuf::from(&pair[1]), PathBuf::from(&pair[3])));
            }
            _ => return Err("invalid_operator_source_pairs"),
        }
    }
    Ok((kar, mtp))
}

pub(super) fn kar_source(args: &[String]) -> Result<Option<(PathBuf, PathBuf)>, &'static str> {
    match args {
        [] => Ok(None),
        [archive_flag, archive, staging_flag, staging]
            if archive_flag == "--kar-archive"
                && staging_flag == "--kar-staging"
                && !archive.is_empty()
                && !staging.is_empty() =>
        {
            Ok(Some((PathBuf::from(archive), PathBuf::from(staging))))
        }
        _ => Err("invalid_kar_operator_arguments"),
    }
}

#[cfg(test)]
mod inherited_source_tests {
    use super::*;

    #[test]
    fn the_sparse_extents_digest_is_exactly_64_hex_digits() {
        assert_eq!(parse_sha256(&"ab".repeat(32)).unwrap(), [0xab; 32]);
        assert_eq!(parse_sha256(&"0F".repeat(32)).unwrap(), [0x0f; 32]);
        for bad in [
            "",
            "ab",
            &"ab".repeat(31),
            &"ab".repeat(33),
            &"zz".repeat(32),
            " abab",
        ] {
            assert!(parse_sha256(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn take_option_removes_one_value_and_refuses_repeats_and_missing_values() {
        let mut args: Vec<String> = ["--a", "1", "--verify-stamps", "/s", "--b"]
            .map(String::from)
            .to_vec();
        assert_eq!(
            take_option(&mut args, "--verify-stamps")
                .unwrap()
                .as_deref(),
            Some("/s")
        );
        assert_eq!(args, ["--a", "1", "--b"].map(String::from));
        assert_eq!(take_option(&mut args, "--verify-stamps").unwrap(), None);
        let mut repeated: Vec<String> = ["--verify-stamps", "/a", "--verify-stamps", "/b"]
            .map(String::from)
            .to_vec();
        assert!(take_option(&mut repeated, "--verify-stamps").is_err());
        let mut missing: Vec<String> = ["--verify-stamps"].map(String::from).to_vec();
        assert!(take_option(&mut missing, "--verify-stamps").is_err());
    }

    #[test]
    fn read_only_file_form_is_exclusive_with_the_fd_and_the_staged_forms() {
        let file = [
            "--kar-archive-file",
            "/assets/a.kar",
            "--kar-provenance",
            "/assets/a.json",
        ]
        .map(String::from);
        let mtp = ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from);
        let parsed =
            operator_sources_with_inherited(&file.iter().chain(&mtp).cloned().collect::<Vec<_>>())
                .unwrap();
        assert_eq!(
            parsed.kar_file,
            Some(("/assets/a.kar".into(), "/assets/a.json".into()))
        );
        assert_eq!((parsed.inherited, parsed.kar), (None, None));
        let fd = ["--kar-archive-fd", "9", "--kar-provenance", "proof.json"].map(String::from);
        let staged = ["--kar-archive", "archive", "--kar-staging", "private"].map(String::from);
        for other in [&fd, &staged, &file] {
            assert!(
                operator_sources_with_inherited(
                    &file.iter().chain(other).cloned().collect::<Vec<_>>()
                )
                .is_err()
            );
        }
        let mut invalid = file.clone();
        invalid[2] = "--kar-staging".into();
        assert!(operator_sources_with_inherited(&invalid).is_err());
        let mut invalid = file.clone();
        invalid[1].clear();
        assert!(operator_sources_with_inherited(&invalid).is_err());
    }

    #[test]
    fn inherited_kar_pair_is_bounded_exclusive_and_keeps_mtp_independent() {
        let inherited =
            ["--kar-archive-fd", "9", "--kar-provenance", "proof.json"].map(String::from);
        let mtp = ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from);
        let expected = OperatorSources {
            kar: None,
            mtp: Some(("pack".into(), "private".into())),
            inherited: Some((9, "proof.json".into())),
            kar_file: None,
        };
        for args in [
            inherited.iter().chain(&mtp).cloned().collect::<Vec<_>>(),
            mtp.iter().chain(&inherited).cloned().collect(),
        ] {
            assert_eq!(operator_sources_with_inherited(&args).unwrap(), expected);
        }
        let kar = ["--kar-archive", "archive", "--kar-staging", "private"].map(String::from);
        assert!(
            operator_sources_with_inherited(
                &inherited.iter().chain(&kar).cloned().collect::<Vec<_>>()
            )
            .is_err()
        );
        assert!(
            operator_sources_with_inherited(
                &inherited
                    .iter()
                    .chain(&inherited)
                    .cloned()
                    .collect::<Vec<_>>()
            )
            .is_err()
        );
        for fd in ["", "0", "1", "2", "-3", "+9", " 9", "1048577", "4294967296"] {
            let mut invalid = inherited.clone();
            invalid[1] = fd.into();
            assert!(operator_sources_with_inherited(&invalid).is_err());
        }
        for length in [1, 2, 3] {
            assert!(operator_sources_with_inherited(&inherited[..length]).is_err());
        }
        let mut invalid = inherited.clone();
        invalid[2] = "--kar-staging".into();
        assert!(operator_sources_with_inherited(&invalid).is_err());
        invalid[2] = "--kar-provenance".into();
        invalid[3].clear();
        assert!(operator_sources_with_inherited(&invalid).is_err());
        assert_eq!(
            operator_sources_with_inherited(&[]).unwrap(),
            OperatorSources {
                kar: None,
                mtp: None,
                inherited: None,
                kar_file: None,
            }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mtp_operator_pairs_are_distinct_closed_and_nonselecting() {
        let mtp = ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from);
        let kar = ["--kar-archive", "archive", "--kar-staging", "kar-private"].map(String::from);
        assert_eq!(
            operator_sources(&mtp).unwrap(),
            (None, Some(("pack".into(), "private".into())))
        );
        for args in [
            mtp.iter().chain(&kar).cloned().collect::<Vec<_>>(),
            kar.iter().chain(&mtp).cloned().collect(),
        ] {
            assert_eq!(
                operator_sources(&args).unwrap(),
                (
                    Some(("archive".into(), "kar-private".into())),
                    Some(("pack".into(), "private".into()))
                )
            );
        }
        assert!(operator_sources(&mtp.iter().chain(&mtp).cloned().collect::<Vec<_>>()).is_err());
        for length in [1, 2, 3] {
            assert!(operator_sources(&mtp[..length]).is_err());
        }
        let mut wrong = mtp;
        wrong[2] = "--kar-staging".into();
        assert!(operator_sources(&wrong).is_err());
        wrong[2] = "--mtp-staging".into();
        wrong[3].clear();
        assert!(operator_sources(&wrong).is_err());
    }
    #[test]
    fn kar_operator_paths_are_paired_and_never_select_a_load_mode() {
        assert_eq!(kar_source(&[]).unwrap(), None);
        let args = ["--kar-archive", "synthetic.kar", "--kar-staging", "private"].map(String::from);
        assert_eq!(
            kar_source(&args).unwrap(),
            Some(("synthetic.kar".into(), "private".into()))
        );
        for length in [1, 2, 3] {
            assert!(kar_source(&args[..length]).is_err());
        }
        let mut wrong = args;
        wrong[2] = "--request-path".into();
        assert!(kar_source(&wrong).is_err());
        wrong[2] = "--kar-staging".into();
        wrong[3].clear();
        assert!(kar_source(&wrong).is_err());
    }
}
