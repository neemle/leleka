//! Cleanup shared by the ring-state owners: close a mapped owner, release a device buffer.
//! A poisoned context forgets the owner instead of touching the driver; any failure poisons the context.

use super::{Context, DeviceBuffer, Error, MappedOwner, Result, combine};

pub(super) fn close_mapped(c: &Context<'_>, mut m: MappedOwner) -> Result<()> {
    let r = if c.is_poisoned() {
        std::mem::forget(m);
        Err(Error::ContextPoisoned)
    } else {
        match c.enter() {
            Ok(g) => combine(m.close(), g.finish()),
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    };
    if r.is_err() {
        c.poison();
        c.retain_driver();
    }
    r
}

pub(super) fn release_state(c: &Context<'_>, b: DeviceBuffer<'_>) -> Result<()> {
    let r = if c.is_poisoned() {
        std::mem::forget(b);
        Err(Error::ContextPoisoned)
    } else {
        b.release()
    };
    if r.is_err() {
        c.poison();
        c.retain_driver();
    }
    r
}
