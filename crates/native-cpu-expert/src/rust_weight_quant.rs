//! Scalar model quantization from pinned GGML 3cf03257, ggml-quants.c.
//! This is the model-file/benchmark reference path, not activation SIMD packing.
use super::rust_dequant::{half, half_rn};
use super::rust_ggml::Kind;
use super::{Error, Result};
const EPS: f32 = 1e-15;
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

mod nearest;
#[allow(unused_imports)]
use nearest::h;
#[allow(unused_imports)]
use nearest::max_signed;
#[allow(unused_imports)]
pub(super) use nearest::nearest;
#[allow(unused_imports)]
use nearest::put_h;
#[allow(unused_imports)]
use nearest::q3;
#[allow(unused_imports)]
use nearest::qkx;
#[allow(unused_imports)]
pub(super) use nearest::qx;
#[allow(unused_imports)]
use nearest::weight;
mod qp;
#[allow(unused_imports)]
use qp::e8_half;
#[allow(unused_imports)]
use qp::pack_ue4;
#[allow(unused_imports)]
use qp::pack4;
#[allow(unused_imports)]
pub(super) use qp::qp;
#[allow(unused_imports)]
use qp::small;
#[allow(unused_imports)]
use qp::ue4;
mod best_fp4;
#[allow(unused_imports)]
use best_fp4::best_fp4;
#[allow(unused_imports)]
use best_fp4::fp4;
#[allow(unused_imports)]
use best_fp4::pack_k2;
#[allow(unused_imports)]
use best_fp4::pack_scale3;
#[allow(unused_imports)]
use best_fp4::pack_scale4;
#[allow(unused_imports)]
use best_fp4::q2k;
#[allow(unused_imports)]
use best_fp4::q3k;
#[allow(unused_imports)]
use best_fp4::ternary;
#[allow(unused_imports)]
use best_fp4::unpack_scale3;
#[allow(unused_imports)]
use best_fp4::unpack_scale4;
mod q45k;
#[allow(unused_imports)]
use q45k::best_iq4;
#[allow(unused_imports)]
use q45k::q6k;
#[allow(unused_imports)]
use q45k::q45k;
mod iq4;
#[allow(unused_imports)]
use iq4::iq4;
#[allow(unused_imports)]
pub(super) use iq4::row_without_iq;
