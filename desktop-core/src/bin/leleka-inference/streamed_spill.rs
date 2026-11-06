//! The streamed-spill execution option.

use super::*;

/// New option is consumed only at tuple boundaries. Values are never scanned.
pub(super) fn operator_streamed_spill_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == STREAMED_SPILL_FLAG {
            if selected {
                return Err("duplicate_streamed_spill_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if [QUEUED_OWNERS_FLAG, OPTIMIZED_FLAG, INTEGER_WINDOWED_FLAG]
            .contains(&args[offset].as_str())
        {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        // Only reuse old profile/source grammar; exact observed argv is untouched.
        ordinary.push(QUEUED_OWNERS_FLAG.into());
    }
    Ok((selected, ordinary))
}

#[cfg(test)]
mod streamed_spill_operator_tests {
    use super::*;
    #[test]
    fn streamed_selection_refuses_conflicts_and_does_not_scan_source_values() {
        let args = [
            "--ranked-expert-profile",
            "/sanitized/profile",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            STREAMED_SPILL_FLAG,
        ]
        .map(String::from);
        let (selected, ordinary) = operator_streamed_spill_execution(&args).unwrap();
        assert!(selected);
        let (queued, parsed) = operator_queued_owners_execution(&ordinary).unwrap();
        assert!(queued);
        let (optimized, profile, rest) = operator_optimized_execution(&parsed).unwrap();
        assert!(optimized && profile.is_some() && rest.is_empty());
        for flag in [
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
            STREAMED_SPILL_FLAG,
        ] {
            assert!(
                operator_streamed_spill_execution(&[STREAMED_SPILL_FLAG.into(), flag.into()])
                    .is_err()
            );
        }
        let opaque = [
            "--kar-archive",
            STREAMED_SPILL_FLAG,
            "--kar-staging",
            "/sanitized/stage",
        ]
        .map(String::from);
        let (selected, preserved) = operator_streamed_spill_execution(&opaque).unwrap();
        assert!(!selected);
        assert_eq!(preserved, opaque);
        assert!(operator_streamed_spill_execution(&["--unpaired".into()]).is_err());
    }
}
