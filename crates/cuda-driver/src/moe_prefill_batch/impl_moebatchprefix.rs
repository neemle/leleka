//! Moved out of the parent module by STRA-338: impl MoeBatchPrefix.

#[allow(unused_imports)]
use super::*;

#[path = "impl_moebatchprefix/combine_stage.rs"]
mod combine_stage;
#[path = "impl_moebatchprefix/impl_moebatchprefix_2.rs"]
mod impl_moebatchprefix_2;
#[path = "impl_moebatchprefix/shared_expert_projections.rs"]
mod shared_expert_projections;
