//! Literal host-side RoPE table builder from `kernels/rope_scaling.hpp` and
//! `kernels/cuda/rope.cu`.  This is source-only: it produces the exact ordered
//! host values and an explicit upload receipt; a selected session must still
//! perform the two H2D copies, registry update and synchronization.
//!
//! The Original intentionally builds the table with f64 `pow`/`sin`/`cos` and
//! converts each result to f32 only after trig.  It does not calculate RoPE
//! angles on the device.  Rust and the Original must be compared on the target
//! libc before this module is used as a numerical-parity claim.

use super::{OriginalSessionSpan, add, mul};
use crate::{Error, Result};

const PI: f64 = 3.14159265358979323846;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OriginalRopeScalingType {
    None,
    Linear,
    YaRN,
}

/// Direct field-for-field source port of `strata::kernels::RopeScaling`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OriginalRopeScaling {
    pub kind: OriginalRopeScalingType,
    pub freq_base: f64,
    pub factor: f64,
    pub freq_scale_in: f64,
    pub orig_ctx: f64,
    pub ext_factor: f64,
    pub attn_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

impl Default for OriginalRopeScaling {
    fn default() -> Self {
        Self {
            kind: OriginalRopeScalingType::None,
            freq_base: 1e7,
            factor: 1.0,
            freq_scale_in: 0.0,
            orig_ctx: 262144.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

impl OriginalRopeScaling {
    pub(crate) fn freq_scale(self) -> f64 {
        if self.kind == OriginalRopeScalingType::None {
            1.0
        } else if self.freq_scale_in > 0.0 {
            self.freq_scale_in
        } else {
            1.0 / self.factor
        }
    }

    pub(crate) fn mscale(self) -> f64 {
        if self.ext_factor == 0.0 {
            self.attn_factor
        } else {
            self.attn_factor * (1.0 + 0.1 * (1.0 / self.freq_scale()).ln())
        }
    }

    fn corr_dim(self, n_rot: usize, beta: f64) -> f64 {
        n_rot as f64 * (self.orig_ctx / (beta * 2.0 * PI)).ln() / (2.0 * self.freq_base.ln())
    }

    pub(crate) fn corr_dims(self, n_rot: usize) -> (f64, f64) {
        let lo = self.corr_dim(n_rot, self.beta_fast).floor().max(0.0);
        let hi = self.corr_dim(n_rot, self.beta_slow).ceil().min((n_rot - 1) as f64);
        (lo, hi)
    }

    /// Equivalent to `rope_scaling_invalid`: values inert under `none` remain
    /// accepted by source policy after frequency-base validation.
    pub(crate) fn validate(self) -> Result<()> {
        if !self.freq_base.is_finite() || self.freq_base <= 1.0 {
            return Err(Error::InvalidQwenShape);
        }
        if self.kind == OriginalRopeScalingType::None {
            return Ok(());
        }
        if !self.factor.is_finite()
            || self.factor < 1.0
            || !self.freq_scale_in.is_finite()
            || self.freq_scale_in < 0.0
            || !self.freq_scale().is_finite()
            || self.freq_scale() <= 0.0
            || !self.orig_ctx.is_finite()
            || self.orig_ctx < 1.0
            || !self.ext_factor.is_finite()
            || self.ext_factor < 0.0
            || !self.attn_factor.is_finite()
            || self.attn_factor <= 0.0
            || !self.beta_fast.is_finite()
            || self.beta_fast <= 0.0
            || !self.beta_slow.is_finite()
            || self.beta_slow <= 0.0
            || !self.mscale().is_finite()
            || self.mscale() <= 0.0
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}

fn yarn_ramp(low: f32, high: f32, pair: usize) -> f32 {
    let denom = (high - low).max(0.001);
    1.0 - (((pair as f32 - low) / denom).clamp(0.0, 1.0))
}

/// `build_rope_table(int,double,...)`, statement order preserved. `shape` is `(n_rot, max_positions)`.
fn fill_plain(cos: &mut [f32], sin: &mut [f32], shape: (usize, usize), scaling: &OriginalRopeScaling) {
    let (n_rot, max_positions) = shape;
    let half = n_rot / 2;
    for p in 0..max_positions {
        for i in 0..half {
            let inv = scaling.freq_base.powf(-2.0 * i as f64 / n_rot as f64);
            let ang = p as f64 * inv;
            cos[p * half + i] = ang.cos() as f32;
            sin[p * half + i] = ang.sin() as f32;
        }
    }
}

/// The scaled (YaRN) form of the table.
fn fill_scaled(cos: &mut [f32], sin: &mut [f32], shape: (usize, usize), scaling: &OriginalRopeScaling) {
    let (n_rot, max_positions) = shape;
    let half = n_rot / 2;
    let fs = scaling.freq_scale();
    let ms = scaling.mscale();
    let (low, high) = scaling.corr_dims(n_rot);
    let correct = scaling.ext_factor != 0.0;
    for p in 0..max_positions {
        for i in 0..half {
            let inv = scaling.freq_base.powf(-2.0 * i as f64 / n_rot as f64);
            let extrap = p as f64 * inv;
            let interp = fs * extrap;
            let mut ang = interp;
            if correct {
                let ramp = yarn_ramp(low as f32, high as f32, i) as f64 * scaling.ext_factor;
                ang = interp * (1.0 - ramp) + extrap * ramp;
            }
            cos[p * half + i] = (ang.cos() * ms) as f32;
            sin[p * half + i] = (ang.sin() * ms) as f32;
        }
    }
}

/// The two independently-owned host tables that source creates before H2D.
pub(crate) struct OriginalRopeTable {
    pub(crate) n_rot: usize,
    pub(crate) max_positions: usize,
    pub(crate) scaling: OriginalRopeScaling,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
}

impl OriginalRopeTable {
    pub(crate) fn build(n_rot: usize, max_positions: usize, scaling: OriginalRopeScaling) -> Result<Self> {
        if n_rot == 0 || n_rot % 2 != 0 || max_positions == 0 {
            return Err(Error::InvalidQwenShape);
        }
        scaling.validate()?;
        let half = n_rot / 2;
        let len = mul(max_positions, half)?;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        cos.try_reserve_exact(len).map_err(|_| Error::HostAllocation)?;
        sin.try_reserve_exact(len).map_err(|_| Error::HostAllocation)?;
        cos.resize(len, 0.0);
        sin.resize(len, 0.0);

        if scaling.kind == OriginalRopeScalingType::None {
            fill_plain(&mut cos, &mut sin, (n_rot, max_positions), &scaling);
        } else {
            fill_scaled(&mut cos, &mut sin, (n_rot, max_positions), &scaling);
        }
        Ok(Self { n_rot, max_positions, scaling, cos, sin })
    }

    pub(crate) fn bytes(&self) -> Result<usize> {
        mul(add(self.cos.len(), self.sin.len())?, 4)
    }

    /// Exact destination selection. The caller must copy `cos` then `sin`,
    /// call the native registry only for n_rot==64, and synchronize before
    /// a capture that can observe the table.
    pub(crate) fn upload_plan(&self, cos: OriginalSessionSpan, sin: OriginalSessionSpan) -> Result<OriginalRopeUpload> {
        let bytes = mul(self.cos.len(), 4)?;
        if cos.bytes != bytes || sin.bytes != bytes {
            return Err(Error::InvalidSize);
        }
        Ok(OriginalRopeUpload { cos, sin, bytes, registry_required: self.n_rot == 64 })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OriginalRopeUpload {
    pub(crate) cos: OriginalSessionSpan,
    pub(crate) sin: OriginalSessionSpan,
    pub(crate) bytes: usize,
    pub(crate) registry_required: bool,
}
