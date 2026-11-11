//! Moved out of the parent module by STRA-338: ENABLE, Rng, Old.

#[allow(unused_imports)]
use super::*;

pub(super) const ENABLE: &str = "LELEKA_PREFILL_STAGE_GPU";

pub(super) struct Rng(pub(super) u64);

pub(super) struct Old<'a> {
    pub(super) context: &'a Context<'a>,
    pub(super) stream: usize,
    pub(super) funcs: &'a Functions,
}
