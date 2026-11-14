//! Prepared activations and the tile kernels that take several rows and activations at once.

use super::{ActRef, BLOCK_ELEMS, KernelError, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES, check_tile, simd};
#[cfg(target_arch="x86_64")]
use super::{avx2_available, avxvnni_available};

/// Largest number of rows or activations in one tile.
pub const TILE_MAX: usize = 4;

/// An activation row prepared for the tile kernels: the "q8r" scales and quants plus the vector forms
/// the AVX-VNNI level reads (see [`ActRef`]).
#[derive(Clone, Debug)]
pub struct PreparedAct {
    pub scales: Vec<f32>,
    pub scales_bcast: Vec<f32>,
    pub quants: Vec<i8>,
    pub corr: Vec<i32>,
}

impl PreparedAct {
    /// `scales` has one entry per 32 quants.
    pub fn new(scales: Vec<f32>, quants: Vec<i8>) -> Result<Self, KernelError> {
        if quants.len() != scales.len() * BLOCK_ELEMS {
            return Err(KernelError::LengthMismatch);
        }
        let mut scales_bcast = vec![0.0; scales.len() * 8];
        let mut corr = vec![0; scales.len() * 8];
        simd::prepare_act(&scales, &quants, &mut scales_bcast, &mut corr);
        Ok(Self {
            scales,
            scales_bcast,
            quants,
            corr,
        })
    }

    pub fn view(&self) -> ActRef<'_> {
        ActRef {
            scales: &self.scales,
            scales_bcast: &self.scales_bcast,
            quants: &self.quants,
            corr: &self.corr,
        }
    }
}

/// A tile of MXFP4 weight rows against prepared activations, portable reference. `out[r * A + a]` is
/// the dot of row `r` with activation `a`; the SIMD levels equal it up to float summation order.
pub fn mxfp4_q8r_tile_scalar(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_tile(x, acts, out, MXFP4_BLOCK_BYTES)?;
    simd::mxfp4_q8r_tile_scalar(x, acts, out);
    Ok(())
}

/// A tile of Q8_0 weight rows against prepared activations, portable reference.
pub fn q8_q8r_tile_scalar(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_tile(x, acts, out, Q8_0_BLOCK_BYTES)?;
    simd::q8_q8r_tile_scalar(x, acts, out);
    Ok(())
}

/// AVX2 level of [`mxfp4_q8r_tile_scalar`]. Every output is bit-identical to the 1x1 tile at this level.
#[cfg(target_arch = "x86_64")]
pub fn mxfp4_q8r_tile_avx2(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_tile(x, acts, out, MXFP4_BLOCK_BYTES)?;
    with_avx2!(simd::x86::mxfp4_q8r_tile_avx2(x, acts, out))
}

/// AVX-VNNI level of [`mxfp4_q8r_tile_scalar`]. Every output is bit-identical to the 1x1 tile at this
/// level; versus AVX2 it differs only in float rounding.
#[cfg(target_arch = "x86_64")]
pub fn mxfp4_q8r_tile_avxvnni(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_tile(x, acts, out, MXFP4_BLOCK_BYTES)?;
    with_avxvnni!(simd::x86::mxfp4_q8r_tile_avxvnni(x, acts, out))
}

/// AVX2 level of [`q8_q8r_tile_scalar`].
#[cfg(target_arch = "x86_64")]
pub fn q8_q8r_tile_avx2(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_tile(x, acts, out, Q8_0_BLOCK_BYTES)?;
    with_avx2!(simd::x86::q8_q8r_tile_avx2(x, acts, out))
}

/// AVX-VNNI level of [`q8_q8r_tile_scalar`].
#[cfg(target_arch = "x86_64")]
pub fn q8_q8r_tile_avxvnni(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_tile(x, acts, out, Q8_0_BLOCK_BYTES)?;
    with_avxvnni!(simd::x86::q8_q8r_tile_avxvnni(x, acts, out))
}
