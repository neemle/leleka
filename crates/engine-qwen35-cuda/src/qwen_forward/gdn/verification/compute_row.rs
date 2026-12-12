//! Row compute of MTP verification, split by owner: the verified row, the `Workspace` it runs in, and accepted-prefix
//! replay on that workspace.

use super::{
    ActiveLease, BindingIdentity, Cell, Context, DeviceBuffer, Error, GdnChunkRow, GdnChunkStart, GdnPrior,
    GdnStateFiniteGuard, LayerId, LayerStorage, PoolRow, ROWS_PER_LAYER, RESERVE, Rc, RefCell, ReplaySeal, Result,
    Stage, TargetStepOrigin, TokenLayer, VerifiedRow, VerifiedRowBuffers, Weak, Workspace, allocate, chain, counts,
    device_bytes, download, driver_error, slots, validate_values, GdnShape,
};

mod verified_row;
pub(in super::super) use verified_row::compute_row;
mod workspace;
mod workspace_replay;
