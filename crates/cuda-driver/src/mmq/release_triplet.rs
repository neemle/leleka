//! Functions: `release_triplet`.
//! Split out of `mmq` to keep its files under the line limit.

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
