//! Groups the submodules `fused_stage_binding`, `gdn_fused_prefix_step_norm_drain`.
//! Split out of `gdn_fused_t1` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "gdn_fused_prefix/fused_stage_binding.rs"]
mod fused_stage_binding;
#[path = "gdn_fused_prefix/gdn_fused_prefix_step_norm_drain.rs"]
mod gdn_fused_prefix_step_norm_drain;
