//! The adaptive-slots execution option.

use super::*;

pub(super) fn operator_adaptive_slots_execution(
    args: &[String],
) -> Result<(bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == ADAPTIVE_SLOTS_FLAG {
            if selected {
                return Err("duplicate_retained_scratch_execution_flag");
            }
            selected = true;
            offset += 1;
        } else if [
            RESIDENT_OWNERS_FLAG,
            RETAINED_SCRATCH_FLAG,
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
        ordinary.push(RESIDENT_OWNERS_FLAG.into());
    }
    Ok((selected, ordinary))
}
