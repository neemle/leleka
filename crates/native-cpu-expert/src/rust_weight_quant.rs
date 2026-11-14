//! Scalar model quantization from pinned GGML 3cf03257, ggml-quants.c.
//! This is the model-file/benchmark reference path, not activation SIMD packing.
use super::rust_dequant::{half, half_rn};
use super::rust_ggml::Kind;
use super::{Error, Result};
const EPS: f32 = 1e-15;
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

mod nearest;
use nearest::h;
use nearest::max_signed;
pub(super) use nearest::nearest;
use nearest::put_h;
use nearest::q3;
use nearest::qkx;
pub(super) use nearest::qx;
mod qp;
use qp::e8_half;
use qp::pack_ue4;
use qp::pack4;
pub(super) use qp::qp;
use qp::small;
use qp::ue4;
mod best_fp4;
use best_fp4::fp4;
use best_fp4::pack_scale4;
use best_fp4::q2k;
use best_fp4::q3k;
use best_fp4::ternary;
use best_fp4::unpack_scale4;
mod q45k;
use q45k::best_iq4;
use q45k::q6k;
use q45k::q45k;
mod iq4;
pub(super) use iq4::row_without_iq;
