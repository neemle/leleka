//! Moved out of the parent module by STRA-338: fn compute_row, impl ActiveLease, impl VerifiedRow, impl Workspace,
//! impl Drop_for_Workspace, impl ReplaySeal ....

#[allow(unused_imports)]
use super::*;

#[path = "compute_row_fn/compute_row_fn_2.rs"]
mod compute_row_fn_2;
#[allow(unused_imports)]
pub(in super::super) use compute_row_fn_2::compute_row;
#[path = "compute_row_fn/impl_workspace.rs"]
mod impl_workspace;
#[path = "compute_row_fn/impl_workspace_2.rs"]
mod impl_workspace_2;
