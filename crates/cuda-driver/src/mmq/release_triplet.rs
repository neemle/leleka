//! Moved out of the parent module by STRA-338: fn release_triplet.

#[allow(unused_imports)]
use super::*;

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
