//! Moved out of the parent module by STRA-338: impl RopeScalingType, impl Default_for_RopeKernelArgs, impl RopeScalingError, impl fmt_Display_for, impl std_error_Error, impl Default_for_RopeScaling ....

#[allow(unused_imports)]
use super::*;

impl RopeScalingType {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Linear => "linear",
            Self::YaRN => "yarn",
        }
    }
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "linear" => Some(Self::Linear),
            "yarn" => Some(Self::YaRN),
            _ => None,
        }
    }
}

impl Default for RopeKernelArgs {
    fn default() -> Self {
        Self {
            freq_scale: 1.0,
            corr_low: 0.0,
            corr_high: 0.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
        }
    }
}

impl RopeScalingError {
    pub fn reason(self) -> &'static str {
        match self {
            Self::FreqBase => "the frequency base must be a finite value above 1",
            Self::Factor => "the scaling factor must be a finite value >= 1",
            Self::FreqScaleIn => "the frequency scale must be finite and positive (0 = 1/factor)",
            Self::ResolvedFreqScale => {
                "the resolved frequency scale must be a finite positive value"
            }
            Self::OrigCtx => "the original (trained) context must be finite and > 0",
            Self::ExtFactor => "the YaRN ext factor must be finite and >= 0",
            Self::AttnFactor => "the attention factor must be finite and > 0",
            Self::Betas => "the YaRN betas must be finite and > 0",
            Self::Mscale => "the resolved magnitude correction must be finite and > 0",
        }
    }
}

impl fmt::Display for RopeScalingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason())
    }
}

impl std::error::Error for RopeScalingError {}

impl Default for RopeScaling {
    fn default() -> Self {
        Self {
            kind: RopeScalingType::None,
            freq_base: DEFAULT_FREQ_BASE,
            factor: 1.0,
            freq_scale_in: 0.0,
            orig_ctx: TRAINED_CONTEXT as f64,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

/// ggml `ggml_rope_yarn_corr_dim`, float64 as in the Original.
pub(super) fn rope_yarn_corr_dim(n_dims: i32, n_ctx_orig: f64, n_rot: f64, base: f64) -> f64 {
    f64::from(n_dims) * (n_ctx_orig / (n_rot * 2.0 * PI)).ln() / (2.0 * base.ln())
}

impl RopeScaling {
    /// The angle shrink (ggml's `freq_scale`).
    pub fn freq_scale(&self) -> f64 {
        if self.kind == RopeScalingType::None {
            return 1.0;
        }
        if self.freq_scale_in > 0.0 {
            self.freq_scale_in
        } else {
            1.0 / self.factor
        }
    }

    /// The magnitude correction; the log term rides on `ext_factor != 0`, not on the type.
    pub fn mscale(&self) -> f64 {
        if self.ext_factor == 0.0 {
            return self.attn_factor;
        }
        self.attn_factor * (1.0 + 0.1 * (1.0 / self.freq_scale()).ln())
    }

    /// The correction window in PAIR indices, clamped to `[0, n_rot - 1]`.
    pub fn corr_dims(&self, n_rot: i32) -> [f64; 2] {
        let start =
            rope_yarn_corr_dim(n_rot, self.orig_ctx, self.beta_fast, self.freq_base).floor();
        let end = rope_yarn_corr_dim(n_rot, self.orig_ctx, self.beta_slow, self.freq_base).ceil();
        let hi = f64::from(n_rot - 1);
        [
            if start < 0.0 { 0.0 } else { start },
            if end > hi { hi } else { end },
        ]
    }

    /// The analytic kernels' constants; `none` returns the identity whatever the other knobs hold.
    pub fn kernel_args(&self, n_rot: i32) -> RopeKernelArgs {
        if self.kind == RopeScalingType::None {
            return RopeKernelArgs::default();
        }
        let cd = self.corr_dims(n_rot);
        RopeKernelArgs {
            freq_scale: self.freq_scale() as f32,
            corr_low: cd[0] as f32,
            corr_high: cd[1] as f32,
            ext_factor: self.ext_factor as f32,
            attn_factor: self.attn_factor as f32,
        }
    }

    /// `rope_scaling_invalid`: the one validity rule. Every value is tested with `is_finite` first so a NaN
    /// cannot slip through a range comparison.
    pub fn validate(&self) -> Result<(), RopeScalingError> {
        if !self.freq_base.is_finite() || self.freq_base <= 1.0 {
            return Err(RopeScalingError::FreqBase);
        }
        if self.kind == RopeScalingType::None {
            return Ok(());
        }
        if !self.factor.is_finite() || self.factor < 1.0 {
            return Err(RopeScalingError::Factor);
        }
        if !self.freq_scale_in.is_finite() || self.freq_scale_in < 0.0 {
            return Err(RopeScalingError::FreqScaleIn);
        }
        let fs = self.freq_scale();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(RopeScalingError::ResolvedFreqScale);
        }
        if !self.orig_ctx.is_finite() || self.orig_ctx < 1.0 {
            return Err(RopeScalingError::OrigCtx);
        }
        if !self.ext_factor.is_finite() || self.ext_factor < 0.0 {
            return Err(RopeScalingError::ExtFactor);
        }
        if !self.attn_factor.is_finite() || self.attn_factor <= 0.0 {
            return Err(RopeScalingError::AttnFactor);
        }
        if !self.beta_fast.is_finite()
            || self.beta_fast <= 0.0
            || !self.beta_slow.is_finite()
            || self.beta_slow <= 0.0
        {
            return Err(RopeScalingError::Betas);
        }
        let ms = self.mscale();
        if !ms.is_finite() || ms <= 0.0 {
            return Err(RopeScalingError::Mscale);
        }
        Ok(())
    }
}

/// `rope_yarn_ramp`: 1 - clamp(y, 0, 1), float32, taking the PAIR index (ggml's `i0 / 2`).
pub fn rope_yarn_ramp(low: f32, high: f32, pair: i32) -> f32 {
    let span = high - low;
    let y = (pair as f32 - low) / if span > 0.001 { span } else { 0.001 };
    let clamped = y.clamp(0.0, 1.0);
    1.0 - clamped
}

/// `rope_scaled_angle`: the analytic paths' float32 contract. Returns `(cos, sin)` with mscale folded in.
pub fn rope_scaled_angle(
    theta_extrap: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale_in: f32,
    pair: i32,
) -> (f32, f32) {
    let mut theta = freq_scale * theta_extrap;
    let mut mscale = mscale_in;
    if ext_factor != 0.0 {
        let ramp_mix = rope_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
    }
    (theta.cos() * mscale, theta.sin() * mscale)
}

impl fmt::Display for RopeTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(f, "invalid rope scaling configuration: {e}"),
            Self::NRot(n) => write!(f, "n_rot {n} must be even and non-zero"),
            Self::TooManyPositions(n) => write!(f, "{n} positions exceed the table limits"),
            Self::BufferLength => f.write_str("output buffer length does not match the row count"),
        }
    }
}

impl std::error::Error for RopeTableError {}

impl From<RopeScalingError> for RopeTableError {
    fn from(e: RopeScalingError) -> Self {
        Self::Config(e)
    }
}

pub(super) fn check_n_rot(n_rot: usize) -> Result<(), RopeTableError> {
    if n_rot == 0 || !n_rot.is_multiple_of(2) || i32::try_from(n_rot).is_err() {
        return Err(RopeTableError::NRot(n_rot));
    }
    Ok(())
}

/// Bytes of the cos plus sin tables (the `with_rope` term in `qsa_state_bytes`).
pub fn rope_table_bytes(n_rot: usize, n_pos: usize) -> Option<u64> {
    let half = (n_rot / 2) as u64;
    (n_pos as u64).checked_mul(half)?.checked_mul(4 * 2)
}
