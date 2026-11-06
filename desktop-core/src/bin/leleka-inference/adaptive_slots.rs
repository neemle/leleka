//! The adaptive-slots execution option.

use super::*;

pub(super) fn operator_adaptive_slots_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    select_execution_flag(
        args,
        ADAPTIVE_SLOTS_FLAG,
        &[
            RESIDENT_OWNERS_FLAG,
            RETAINED_SCRATCH_FLAG,
            STREAMED_SPILL_FLAG,
            QUEUED_OWNERS_FLAG,
            OPTIMIZED_FLAG,
            INTEGER_WINDOWED_FLAG,
        ],
        "duplicate_retained_scratch_execution_flag",
        RESIDENT_OWNERS_FLAG,
    )
}
