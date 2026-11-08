//! Moved out of the parent module by STRA-338: impl GdnBatchPrefix.

#[allow(unused_imports)]
use super::*;

#[path = "gdn_batch_prefix/native_projection.rs"]
mod native_projection;
#[path = "gdn_batch_prefix/qkv_and_z_projections.rs"]
mod qkv_and_z_projections;
#[path = "gdn_batch_prefix/recurrence_and_output.rs"]
mod recurrence_and_output;
