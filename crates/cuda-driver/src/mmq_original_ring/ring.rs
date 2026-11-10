//! Moved out of the parent module by STRA-338: impl Ring.

#[allow(unused_imports)]
use super::*;

#[path = "ring/ring_construction.rs"]
mod ring_construction;
#[path = "ring/ring_gather_and_finish.rs"]
mod ring_gather_and_finish;
mod ring_init;
#[path = "ring/ring_prefetch.rs"]
mod ring_prefetch;
pub(super) use ring_prefetch::profile_prefetch;
#[path = "ring/ring_stage_expert_copies.rs"]
mod ring_stage_expert_copies;
pub(super) use ring_init::RingPlan;
