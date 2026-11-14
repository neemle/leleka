//! The `GdnStateMirror` methods by phase: construction, admission and compute, then publish, adopt and close.

use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, GdnPending, GdnPrior, GdnStateKey, GdnStateMirror,
    MIRROR_BYTES, MirrorAuthority, MirrorNext, MirrorReadout, PendingContents, Rc, RecurrenceOperands, Result,
    STATE_ELEMENTS, StepBuffers, TokenLayer, VALUES, allocate, download, driver_error, preflight_budget,
    upload_checked, validate_values,
};

mod state_mirror_compute_and_admit;
mod state_mirror_publish_and_close;
