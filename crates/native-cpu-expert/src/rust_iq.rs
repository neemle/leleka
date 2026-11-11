//! Literal integer format decode and distinct Original/GGML float reductions.
use super::rust_codebooks::*;
use super::rust_simd::{half, hsum_ggml, hsum_original, prefetch, signs32};
use super::rust_types::{Q8K, Q8Zero};
use std::arch::x86_64::*;

#[cfg(test)]
mod tests;

mod u16;
#[allow(unused_imports)]
use u16::decode;
#[allow(unused_imports)]
use u16::decoded;
#[allow(unused_imports)]
pub(super) use u16::dot_multi256;
#[allow(unused_imports)]
pub(super) use u16::dot_multi512;
#[allow(unused_imports)]
use u16::dot_multi512_tn;
#[allow(unused_imports)]
use u16::factor;
#[allow(unused_imports)]
pub(super) use u16::format_bytes;
#[allow(unused_imports)]
use u16::iq3_half;
#[allow(unused_imports)]
use u16::iq3_multi_fast;
#[allow(unused_imports)]
use u16::u16;
#[allow(unused_imports)]
use u16::u32;
mod dot_multi512_impl;
#[allow(unused_imports)]
use dot_multi512_impl::dot_multi512_impl;
#[allow(unused_imports)]
pub(super) use dot_multi512_impl::dot_single;
#[allow(unused_imports)]
use dot_multi512_impl::dot_single_generic;
#[allow(unused_imports)]
use dot_multi512_impl::dot_single_iq3;
#[allow(unused_imports)]
use dot_multi512_impl::iq3_single_fast;
#[allow(unused_imports)]
pub(super) use dot_multi512_impl::iq4nl;
#[allow(unused_imports)]
use dot_multi512_impl::iq4xs;
mod iq4nl_n;
#[allow(unused_imports)]
use iq4nl_n::iq4nl_n;
