//! Groups the submodules `verified_row_compute_and_lease`, `workspace`, `workspace_replay`.
//! Split out of `verification` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "compute_row/verified_row_compute_and_lease.rs"]
mod verified_row_compute_and_lease;
#[allow(unused_imports)]
pub(in super::super) use verified_row_compute_and_lease::compute_row;
#[path = "compute_row/workspace.rs"]
mod workspace;
#[path = "compute_row/workspace_replay.rs"]
mod workspace_replay;
