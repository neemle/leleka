//! Moved out of the parent module by STRA-338: impl GdnBatchPrefix.

#[allow(unused_imports)]
use super::*;

#[path = "impl_gdnbatchprefix/native_projection.rs"]
mod native_projection;
#[path = "impl_gdnbatchprefix/qkv_and_z_projections.rs"]
mod qkv_and_z_projections;
#[path = "impl_gdnbatchprefix/recurrence_and_output.rs"]
mod recurrence_and_output;
