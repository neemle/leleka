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

mod set_oracle_q8_zero_fn;
#[allow(unused_imports)]
use set_oracle_q8_zero_fn::dot32;
#[allow(unused_imports)]
pub(super) use set_oracle_q8_zero_fn::half;
#[allow(unused_imports)]
pub(super) use set_oracle_q8_zero_fn::legacy_supported;
#[allow(unused_imports)]
pub use set_oracle_q8_zero_fn::oracle_q8_zero_enabled;
#[allow(unused_imports)]
use set_oracle_q8_zero_fn::row;
#[allow(unused_imports)]
use set_oracle_q8_zero_fn::row_oracle;
#[allow(unused_imports)]
use set_oracle_q8_zero_fn::row256;
#[allow(unused_imports)]
use set_oracle_q8_zero_fn::row512;
#[allow(unused_imports)]
pub use set_oracle_q8_zero_fn::set_oracle_q8_zero;
#[allow(unused_imports)]
use set_oracle_q8_zero_fn::unpack32;
mod admit_fn;
#[allow(unused_imports)]
use admit_fn::admit;
#[allow(unused_imports)]
pub use admit_fn::down_rows;
#[allow(unused_imports)]
pub use admit_fn::expert;
#[allow(unused_imports)]
pub use admit_fn::expert_quantized;
#[allow(unused_imports)]
pub use admit_fn::expert_scalar;
#[allow(unused_imports)]
pub use admit_fn::gate_up_rows;
mod row_slices;
#[allow(unused_imports)]
use row_slices::{activation_refs, down_row, gate_row, store_cells, store_silu_cells, up_row};
mod gate_each_fn;
#[allow(unused_imports)]
pub(super) use gate_each_fn::down_each;
#[allow(unused_imports)]
pub(super) use gate_each_fn::gate_each;
#[allow(unused_imports)]
pub(super) use gate_each_fn::whole_single;
