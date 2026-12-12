//! The `GdnStateMirror` methods by phase: construction, admission and compute, then publish, adopt and close.
use crate::qwen_forward::gdn::shape_of;

use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, GdnPending, GdnPrior, GdnStateKey, GdnStateMirror,
    MirrorAuthority, MirrorNext, MirrorReadout, PendingContents, Rc, RecurrenceOperands, Result, StepBuffers,
    TokenLayer, allocate, download, driver_error, preflight_budget, upload_checked, validate_values, GdnShape,
};

mod mirror_compute;
mod mirror_publish;
