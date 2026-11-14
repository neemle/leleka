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
pub(super) use alloc::free;
use alloc::grid;
pub(super) use alloc::init;
use alloc::put_h;
use alloc::totals;
use alloc::{CandidateStep, QuantTarget, quant_candidates};
mod iq2_xxs;
use iq2_xxs::iq2_xs;
use iq2_xxs::iq2_xxs;
mod iq3;
use iq3::iq2_s;
use iq3::iq3;
use iq3::pairs;
mod grid;
use grid::iq1_s;
mod iq1_m;
pub(super) use iq1_m::row;
