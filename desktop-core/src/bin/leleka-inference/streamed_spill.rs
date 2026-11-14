//! The streamed-spill execution option.

use super::{INTEGER_WINDOWED_FLAG, OPTIMIZED_FLAG, QUEUED_OWNERS_FLAG, STREAMED_SPILL_FLAG, select_execution_flag};
#[cfg(test)]
use super::{operator_optimized_execution, operator_queued_owners_execution};

/// New option is consumed only at tuple boundaries. Values are never scanned.
pub(super) fn operator_streamed_spill_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    select_execution_flag(
        args,
        STREAMED_SPILL_FLAG,
        &[QUEUED_OWNERS_FLAG, OPTIMIZED_FLAG, INTEGER_WINDOWED_FLAG],
        "duplicate_streamed_spill_execution_flag",
        QUEUED_OWNERS_FLAG,
    )
}

#[cfg(test)]
mod streamed_spill_operator_tests {
    use super::*;

    fn assert_conflicts_refused() {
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
    }

    fn assert_values_stay_opaque() {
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
        assert_conflicts_refused();
        assert_values_stay_opaque();
    }
}
