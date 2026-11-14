//! Shared test types of the GR GPU proofs: the LELEKA_PREFILL_STAGE_GPU switch that enables them, the xorshift
//! random generator (Rng) that makes their inputs reproducible, and the Launch tuple describing one kernel launch.

use super::{A, KernelModule};

pub(super) const ENABLE: &str = "LELEKA_PREFILL_STAGE_GPU";

pub(super) struct Rng(pub(super) u64);

pub(super) type Launch<'m> = (&'m KernelModule, usize, usize, u32, Vec<A>);
