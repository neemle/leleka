//! Which execution the operator selected: the experimental flags, the public output and the ranked profile.

use super::{
    Failure, OriginalServeMode, PathBuf, RankedExpertProfileSource, operator_adaptive_slots_execution,
    operator_execution, operator_optimized_execution, operator_public_evaluation_output,
    operator_queued_owners_execution, operator_resident_owners_execution, operator_retained_scratch_execution,
    operator_streamed_spill_execution,
};

/// The execution flags found in the command line; at most one family may be selected.
pub(super) struct Selection {
    pub(super) public_output: Option<PathBuf>,
    pub(super) adaptive_slots: bool,
    pub(super) resident_owners: bool,
    pub(super) retained_scratch: bool,
    pub(super) streamed_spill: bool,
    pub(super) queued_owners: bool,
    pub(super) optimized: bool,
    pub(super) integer_windowed: bool,
    pub(super) ranked_profile: Option<RankedExpertProfileSource>,
}

type FlagParser = fn(&[String]) -> Result<(bool, Vec<String>), &'static str>;

impl Selection {
    /// An explicit experimental execution flag is an explicit preview choice unless the mode is also given.
    fn explicit_preview(&self) -> bool {
        self.adaptive_slots
            || self.resident_owners
            || self.retained_scratch
            || self.streamed_spill
            || self.queued_owners
            || self.optimized
            || self.integer_windowed
    }
}

/// Consume one execution flag from `rest` and say whether it was given.
fn take_selection(rest: &mut Vec<String>, parse: FlagParser) -> Result<bool, &'static str> {
    let (selected, remaining) = parse(rest)?;
    *rest = remaining;
    Ok(selected)
}

/// Read the execution flags of the `extra` arguments; the source arguments remain.
pub(super) fn select_execution(extra: &[String]) -> Result<(Selection, Vec<String>), Failure> {
    let (mut selection, rest) = select_owner_flags(extra)?;
    let source_args = select_optimized(&mut selection, &rest)?;
    Ok((selection, source_args))
}

/// The public output pair and the adaptive-slots, resident, scratch, spill and queued-owner flags.
fn select_owner_flags(extra: &[String]) -> Result<(Selection, Vec<String>), Failure> {
    let (public_output, mut rest) = operator_public_evaluation_output(extra)?;
    let adaptive_slots = take_selection(&mut rest, operator_adaptive_slots_execution)?;
    if public_output.is_some() && !adaptive_slots {
        return Err("public_evaluation_requires_adaptive_slots".into());
    }
    let selection = Selection {
        public_output,
        adaptive_slots,
        resident_owners: take_selection(&mut rest, operator_resident_owners_execution)?,
        retained_scratch: take_selection(&mut rest, operator_retained_scratch_execution)?,
        streamed_spill: take_selection(&mut rest, operator_streamed_spill_execution)?,
        queued_owners: take_selection(&mut rest, operator_queued_owners_execution)?,
        optimized: false,
        integer_windowed: false,
        ranked_profile: None,
    };
    Ok((selection, rest))
}

/// The optimized flag with its ranked profile and the old integer flag; returns the source arguments.
fn select_optimized(selection: &mut Selection, rest: &[String]) -> Result<Vec<String>, Failure> {
    let (optimized, ranked_profile, ordinary) = operator_optimized_execution(rest)?;
    let (integer_windowed, source_args) = operator_execution(&ordinary)?;
    if optimized && integer_windowed {
        return Err("conflicting_experimental_execution_flags".into());
    }
    selection.optimized = optimized;
    selection.integer_windowed = integer_windowed;
    selection.ranked_profile = ranked_profile;
    Ok(source_args)
}

/// The serve mode: the requested one, else preview for an explicit experimental flag, else auto.
pub(super) fn select_mode(
    requested: Option<OriginalServeMode>,
    selection: &Selection,
    observed: bool,
) -> Result<OriginalServeMode, &'static str> {
    let explicit_preview = selection.explicit_preview();
    let mode = match requested {
        Some(mode) => mode,
        None if explicit_preview => OriginalServeMode::Preview,
        None => OriginalServeMode::Auto,
    };
    if mode == OriginalServeMode::Original && (explicit_preview || observed) {
        return Err("conflicting_experimental_execution_flags");
    }
    Ok(mode)
}
