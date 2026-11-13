//! Groups the submodules `state_mirror_compute_and_admit`, `state_mirror_publish_and_close`.
//! Split out of `mirror` to keep its files under the line limit.

use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, GdnPending, GdnPrior, GdnStateKey, GdnStateMirror,
    MIRROR_BYTES, MirrorAuthority, MirrorNext, MirrorReadout, PendingContents, Rc, RecurrenceOperands, Result,
    STATE_ELEMENTS, StepBuffers, TokenLayer, VALUES, allocate, download, driver_error, preflight_budget,
    upload_checked, validate_values,
};

#[path = "gdn_state_mirror_methods/state_mirror_compute_and_admit.rs"]
mod state_mirror_compute_and_admit;
#[path = "gdn_state_mirror_methods/state_mirror_publish_and_close.rs"]
mod state_mirror_publish_and_close;
