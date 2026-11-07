//! Pinned GGML IQ model quantizers and exact distance/index ordered neighbors.
use super::rust_dequant::half_rn;
use super::rust_ggml::Kind;
use super::rust_quant_grids::*;
use super::rust_weight_quant::{nearest, qp, sum_squares};
use super::{Error, Result};
use std::sync::{Arc, Mutex};
struct Grid {
    points: Vec<[i8; 8]>,
    map: Vec<i32>,
    neighbors: Vec<u16>,
    dim: usize,
    bits: usize,
}
static CACHE: Mutex<[Option<Arc<Grid>>; 6]> = Mutex::new([None, None, None, None, None, None]);
const XP: [f32; 3] = [-0.875, 0.125, 1.125];
const XM: [f32; 3] = [-1.125, -0.125, 0.875];
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pair {
    value: f32,
    index: i32,
}
unsafe extern "C" {
    fn qsort(
        base: *mut std::ffi::c_void,
        n: usize,
        size: usize,
        compare: unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void) -> i32,
    );
}

mod block_stats;
#[allow(unused_imports)]
use block_stats::{block_weights, max_abs, max_value, negate_signs, square_roots};
mod candidates;
#[allow(unused_imports)]
use candidates::{Folded, Plan, refit_off_grid, search_scale};
mod iq1_split;
#[allow(unused_imports)]
use iq1_split::{Split, accumulate_group, flip_levels, three_levels};
mod alloc_fn;
#[allow(unused_imports)]
use alloc_fn::alloc;
#[allow(unused_imports)]
pub(super) use alloc_fn::free;
#[allow(unused_imports)]
use alloc_fn::grid;
#[allow(unused_imports)]
use alloc_fn::grid_kind;
#[allow(unused_imports)]
pub(super) use alloc_fn::init;
#[allow(unused_imports)]
use alloc_fn::put_h;
#[allow(unused_imports)]
use alloc_fn::quant_candidates;
#[allow(unused_imports)]
use alloc_fn::signs;
#[allow(unused_imports)]
use alloc_fn::totals;
mod iq2_xxs_fn;
#[allow(unused_imports)]
use iq2_xxs_fn::iq2_xs;
#[allow(unused_imports)]
use iq2_xxs_fn::iq2_xxs;
mod iq3_fn;
#[allow(unused_imports)]
use iq3_fn::compare_pair;
#[allow(unused_imports)]
use iq3_fn::iq2_s;
#[allow(unused_imports)]
use iq3_fn::iq3;
#[allow(unused_imports)]
use iq3_fn::pairs;
mod impl_grid;
#[allow(unused_imports)]
use impl_grid::iq1_s;
mod iq1_m_fn;
#[allow(unused_imports)]
use iq1_m_fn::iq1_m;
#[allow(unused_imports)]
pub(super) use iq1_m_fn::row;
