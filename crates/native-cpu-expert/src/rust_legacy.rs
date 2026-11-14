//! Original expert.cpp planar Q2, oracle, row-range and scalar benchmark entrypoints.
//! These are numerical owners only; they carry no model/source authority.
use super::rust_simd::{hsum_original, silu};
use super::rust_types::ActQ;
use super::{Error, FF, H, MAX_ROWS, Result};
use std::{
    arch::x86_64::*,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
pub const BLOB: usize = 1_382_400;
const D_CODES: usize = 2 * FF * 640;
const GU_SCALES: usize = D_CODES + H * 160;
const D_SCALES: usize = GU_SCALES + 2 * FF * 40 * 2;
static ORACLE: AtomicBool = AtomicBool::new(false);
pub struct PlanarActivation(pub(super) ActQ);
#[repr(C, align(64))]
pub struct PlanarScratch {
    a2: [PlanarActivation; MAX_ROWS],
    ff: [[f32; FF]; MAX_ROWS],
    single: SingleScratch,
}

#[repr(C, align(64))]
pub(super) struct SingleScratch {
    _a1: ActQ,
    a2: PlanarActivation,
    ff: [f32; FF],
}

#[cfg(test)]
mod tests;

mod set_oracle_q8_zero;
pub(super) use set_oracle_q8_zero::half;
pub(super) use set_oracle_q8_zero::legacy_supported;
pub use set_oracle_q8_zero::oracle_q8_zero_enabled;
use set_oracle_q8_zero::row;
#[cfg(test)]
use set_oracle_q8_zero::row256;
pub use set_oracle_q8_zero::set_oracle_q8_zero;
mod pair_rows;
use pair_rows::{GateUpOut, act_refs, down_row, gate_up_pair};
mod admit;
pub use admit::down_rows;
pub use admit::expert;
pub use admit::expert_quantized;
pub use admit::expert_scalar;
pub use admit::gate_up_rows;
mod gate_each;
pub(super) use gate_each::down_each;
pub(super) use gate_each::gate_each;
pub(super) use gate_each::whole_single;
