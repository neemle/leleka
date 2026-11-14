//! The retained-scratch execution option.

use super::{
    INTEGER_WINDOWED_FLAG, OPTIMIZED_FLAG, QUEUED_OWNERS_FLAG, RETAINED_SCRATCH_FLAG, STREAMED_SPILL_FLAG,
    select_execution_flag,
};
#[cfg(test)]
use super::{operator_optimized_execution, operator_queued_owners_execution, operator_streamed_spill_execution};

pub(super) fn operator_retained_scratch_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    select_execution_flag(
        args,
        RETAINED_SCRATCH_FLAG,
        &[
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ],
        "duplicate_retained_scratch_execution_flag",
        STREAMED_SPILL_FLAG,
    )
}

#[cfg(test)]
mod retained_scratch_operator_tests {
    use super::*;

    fn assert_mixed_modes_refused() {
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
    }

    fn assert_values_stay_opaque() {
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
        assert_mixed_modes_refused();
        assert_values_stay_opaque();
    }
}
