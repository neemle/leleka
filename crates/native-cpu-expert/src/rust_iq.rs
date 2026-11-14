//! Literal integer format decode and distinct Original/GGML float reductions.
use super::rust_codebooks::*;
use super::rust_simd::{half, hsum_ggml, hsum_original, prefetch, signs32};
use super::rust_types::{Q8K, Q8Zero};
use std::arch::x86_64::*;

#[cfg(test)]
mod tests;

mod u16;
use u16::decode;
use u16::decoded;
pub(super) use u16::dot_multi256;
pub(super) use u16::dot_multi512;
use u16::factor;
pub(super) use u16::format_bytes;
use u16::iq3_half;
use u16::u16;
mod dot_multi512;
use dot_multi512::dot_multi512_impl;
pub(super) use dot_multi512::dot_single;
#[cfg(test)]
use dot_multi512::dot_single_generic;
#[cfg(test)]
use dot_multi512::dot_single_iq3;
pub(super) use dot_multi512::iq4nl;
mod iq4nl_n;
use iq4nl_n::iq4nl_n;
