//! The resident-owners execution option.

use super::{
    INTEGER_WINDOWED_FLAG, OPTIMIZED_FLAG, QUEUED_OWNERS_FLAG, RESIDENT_OWNERS_FLAG, RETAINED_SCRATCH_FLAG,
    STREAMED_SPILL_FLAG, select_execution_flag,
};

pub(super) fn operator_resident_owners_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    select_execution_flag(
        args,
        RESIDENT_OWNERS_FLAG,
        &[
            RETAINED_SCRATCH_FLAG,
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ],
        "duplicate_retained_scratch_execution_flag",
        RETAINED_SCRATCH_FLAG,
    )
}
