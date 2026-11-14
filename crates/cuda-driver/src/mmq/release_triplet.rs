//! Releases the three device buffers of an MMQ projection in reverse order, keeps the first error and
//! poisons the context when any release fails; shared by the experiment and workspace cleanup paths.

use super::{Context, DeviceBuffer, Result};

pub(super) fn release_triplet(context: &Context<'_>, buffers: [Option<DeviceBuffer<'_>>; 3]) -> Result<()> {
    let mut first = Ok(());
    for buffer in buffers.into_iter().rev().flatten() {
        let result = buffer.release();
        if first.is_ok() {
            first = result;
        }
    }
    if first.is_err() {
        context.poisoned.set(true);
    }
    first
}
