//! Pinned GGML IQ model quantizers and exact distance/index ordered neighbors.
use super::rust_dequant::half_rn;
use super::rust_ggml::Kind;
use super::rust_quant_grids::*;
use super::rust_weight_quant::{nearest, qp};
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

mod alloc;
#[allow(unused_imports)]
use alloc::alloc;
#[allow(unused_imports)]
pub(super) use alloc::free;
#[allow(unused_imports)]
use alloc::grid;
#[allow(unused_imports)]
use alloc::grid_kind;
#[allow(unused_imports)]
pub(super) use alloc::init;
#[allow(unused_imports)]
use alloc::put_h;
#[allow(unused_imports)]
use alloc::signs;
#[allow(unused_imports)]
use alloc::totals;
#[allow(unused_imports)]
use alloc::{CandidateStep, QuantTarget, quant_candidates};
mod iq2_xxs;
#[allow(unused_imports)]
use iq2_xxs::iq2_xs;
#[allow(unused_imports)]
use iq2_xxs::iq2_xxs;
mod iq3;
#[allow(unused_imports)]
use iq3::compare_pair;
#[allow(unused_imports)]
use iq3::iq2_s;
#[allow(unused_imports)]
use iq3::iq3;
#[allow(unused_imports)]
use iq3::pairs;
mod grid;
#[allow(unused_imports)]
use grid::iq1_s;
mod iq1_m;
#[allow(unused_imports)]
use iq1_m::iq1_m;
#[allow(unused_imports)]
pub(super) use iq1_m::row;
