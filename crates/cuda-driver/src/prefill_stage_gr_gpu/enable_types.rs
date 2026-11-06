//! Moved out of the parent module by STRA-338: ENABLE, Rng, Launch.

#[allow(unused_imports)]
use super::*;

pub(super) const ENABLE: &str = "LELEKA_PREFILL_STAGE_GPU";

pub(super) struct Rng(pub(super) u64);

pub(super) type Launch<'m> = (&'m KernelModule, usize, usize, u32, Vec<A>);
