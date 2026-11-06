//! Scalar model quantization from pinned GGML 3cf03257, ggml-quants.c.
//! This is the model-file/benchmark reference path, not activation SIMD packing.
use super::rust_dequant::{half, half_rn};
use super::rust_ggml::Kind;
use super::{Error, Result};
const EPS: f32 = 1e-15;
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

mod nearest_fn;
#[allow(unused_imports)]
use nearest_fn::Sums;
#[allow(unused_imports)]
use nearest_fn::h;
#[allow(unused_imports)]
use nearest_fn::max_signed;
#[allow(unused_imports)]
pub(super) use nearest_fn::nearest;
#[allow(unused_imports)]
use nearest_fn::put_h;
#[allow(unused_imports)]
use nearest_fn::q3;
#[allow(unused_imports)]
use nearest_fn::qkx;
#[allow(unused_imports)]
pub(super) use nearest_fn::qx;
#[allow(unused_imports)]
pub(super) use nearest_fn::sum_squares;
#[allow(unused_imports)]
use nearest_fn::weight;
mod qp_fn;
#[allow(unused_imports)]
use qp_fn::e8_half;
#[allow(unused_imports)]
use qp_fn::pack_ue4;
#[allow(unused_imports)]
use qp_fn::pack4;
#[allow(unused_imports)]
pub(super) use qp_fn::qp;
#[allow(unused_imports)]
use qp_fn::small;
#[allow(unused_imports)]
use qp_fn::ue4;
mod best_fp4_fn;
#[allow(unused_imports)]
use best_fp4_fn::best_fp4;
#[allow(unused_imports)]
use best_fp4_fn::fp4;
#[allow(unused_imports)]
use best_fp4_fn::pack_k2;
#[allow(unused_imports)]
use best_fp4_fn::pack_scale3;
#[allow(unused_imports)]
use best_fp4_fn::pack_scale4;
#[allow(unused_imports)]
use best_fp4_fn::q2k;
#[allow(unused_imports)]
use best_fp4_fn::q3k;
#[allow(unused_imports)]
use best_fp4_fn::ternary;
#[allow(unused_imports)]
use best_fp4_fn::unpack_scale3;
#[allow(unused_imports)]
use best_fp4_fn::unpack_scale4;
mod q45k_fn;
#[allow(unused_imports)]
use q45k_fn::best_iq4;
#[allow(unused_imports)]
use q45k_fn::q6k;
#[allow(unused_imports)]
use q45k_fn::q45k;
mod iq4_fn;
#[allow(unused_imports)]
use iq4_fn::iq4;
#[allow(unused_imports)]
pub(super) use iq4_fn::row_without_iq;
