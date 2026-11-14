//! Cancellation and cleanup helpers shared by the ephemeral routed owner and its mapped stage: the rule that only an
//! observed executor cancel on a healthy owner keeps the owner alive, and the buffer and slot release functions that
//! keep the first error while still closing every buffer.

use super::{Buffers, Cell, Error, Result, Slot, Stage, driver_error};

/// A genuinely observed cancellation: the executor's cancelled closure returned true during
/// THIS loan. The error code alone never qualifies (it is shared with other producers).
pub(super) fn healthy_cancel(error: &Error, observed: bool, failed: bool, poisoned: bool) -> bool {
    observed && !failed && !poisoned && matches!(error, Error::Unsupported(Stage::Executor))
}
/// Wrap the real `cancelled` closure so a `true` answer is recorded in `observed`. The flag is
/// set only here, never from an error value, and starts false for each loan.
pub(in crate::qwen_forward) fn observe_cancel<'a>(
    observed: &'a Cell<bool>,
    cancelled: &'a mut impl FnMut() -> bool,
) -> impl FnMut() -> bool + 'a {
    move || {
        let answer = cancelled();
        if answer {
            observed.set(true);
        }
        answer
    }
}
pub(super) fn combine<T>(primary: Result<T>, cleanup: Result<()>) -> Result<T> {
    match primary {
        Err(error) => Err(error),
        Ok(value) => cleanup.map(|()| value),
    }
}
pub(super) fn close_buffers(buffers: &mut Buffers<'_>) -> Result<()> {
    let mut result = Ok(());
    for buffer in buffers {
        if let Some(buffer) = buffer.take() {
            result = combine(result, buffer.release().map_err(driver_error));
        }
    }
    result
}
pub(super) fn close_slot(slot: Slot<'_>) -> Result<()> {
    match slot {
        Slot::Idle { mut buffers, .. } | Slot::Completed { mut buffers, .. } => close_buffers(&mut buffers),
        Slot::Pending { copy, .. } => copy.close().map_err(driver_error),
        Slot::InUse => Ok(()),
    }
}
pub(super) fn empty_slot<'ctx>() -> Slot<'ctx> {
    Slot::Idle { layer: None, buffers: std::array::from_fn(|_| None) }
}
