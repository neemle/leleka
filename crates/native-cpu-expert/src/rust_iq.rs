//! Literal integer format decode and distinct Original/GGML float reductions.
use super::rust_codebooks::*;
use super::rust_simd::{half, hsum_ggml, hsum_original, prefetch, signs32};
use super::rust_types::{Q8K, Q8Zero};
use std::arch::x86_64::*;

#[cfg(test)]
mod tests;

mod u16_fn;
#[allow(unused_imports)]
use u16_fn::decode;
#[allow(unused_imports)]
use u16_fn::decoded;
#[allow(unused_imports)]
pub(super) use u16_fn::dot_multi256;
#[allow(unused_imports)]
pub(super) use u16_fn::dot_multi512;
#[allow(unused_imports)]
use u16_fn::dot_multi512_tn;
#[allow(unused_imports)]
use u16_fn::factor;
#[allow(unused_imports)]
pub(super) use u16_fn::format_bytes;
#[allow(unused_imports)]
use u16_fn::iq3_half;
#[allow(unused_imports)]
use u16_fn::iq3_multi_fast;
#[allow(unused_imports)]
use u16_fn::u16;
#[allow(unused_imports)]
use u16_fn::u32;
mod dot_multi512_impl_fn;
#[allow(unused_imports)]
use dot_multi512_impl_fn::dot_multi512_impl;
#[allow(unused_imports)]
pub(super) use dot_multi512_impl_fn::dot_single;
#[allow(unused_imports)]
use dot_multi512_impl_fn::dot_single_generic;
#[allow(unused_imports)]
use dot_multi512_impl_fn::dot_single_iq3;
#[allow(unused_imports)]
use dot_multi512_impl_fn::iq3_single_fast;
#[allow(unused_imports)]
pub(super) use dot_multi512_impl_fn::iq4nl;
#[allow(unused_imports)]
use dot_multi512_impl_fn::iq4xs;
mod iq4nl_n_fn;
#[allow(unused_imports)]
use iq4nl_n_fn::iq4nl_codes;
#[allow(unused_imports)]
use iq4nl_n_fn::iq4nl_n;
