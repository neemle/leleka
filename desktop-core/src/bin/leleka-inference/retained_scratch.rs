//! The retained-scratch execution option.

use super::*;

pub(super) fn operator_retained_scratch_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == RETAINED_SCRATCH_FLAG {
            if selected {
                return Err("duplicate_retained_scratch_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if [
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ]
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
        ordinary.push(STREAMED_SPILL_FLAG.into());
    }
    Ok((selected, ordinary))
}

#[cfg(test)]
mod retained_scratch_operator_tests {
    use super::*;
    #[test]
    fn retained_scratch_selection_preserves_opaque_values_and_refuses_mixed_modes() {
        let args = [
            "--ranked-expert-profile",
            "sanitized",
            "--expert-profile-sha256",
            "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            RETAINED_SCRATCH_FLAG,
        ]
        .map(String::from);
        let (scratch, s) = operator_retained_scratch_execution(&args).unwrap();
        assert!(scratch);
        let (stream, s) = operator_streamed_spill_execution(&s).unwrap();
        assert!(stream);
        let (queued, s) = operator_queued_owners_execution(&s).unwrap();
        assert!(queued);
        let (optimized, profile, rest) = operator_optimized_execution(&s).unwrap();
        assert!(optimized && profile.is_some() && rest.is_empty());
        for flag in [
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
            RETAINED_SCRATCH_FLAG,
        ] {
            assert!(
                operator_retained_scratch_execution(&[RETAINED_SCRATCH_FLAG.into(), flag.into()])
                    .is_err()
            );
        }
        let opaque = [
            "--kar-archive",
            RETAINED_SCRATCH_FLAG,
            "--kar-staging",
            "sanitized",
        ]
        .map(String::from);
        let (selected, unchanged) = operator_retained_scratch_execution(&opaque).unwrap();
        assert!(!selected);
        assert_eq!(unchanged, opaque);
    }
}
