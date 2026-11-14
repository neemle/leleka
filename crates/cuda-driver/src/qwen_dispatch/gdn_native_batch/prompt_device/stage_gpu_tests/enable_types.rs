//! Defines `Rng`, `Old`.
//! ENABLE, Rng, Old.

use super::{Context, Functions};

pub(super) const ENABLE: &str = "LELEKA_PREFILL_STAGE_GPU";

pub(super) struct Rng(pub(super) u64);

pub(super) struct Old<'a> {
    pub(super) context: &'a Context<'a>,
    pub(super) stream: usize,
    pub(super) funcs: &'a Functions,
}
