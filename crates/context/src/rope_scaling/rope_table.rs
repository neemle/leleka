//! The `RopeTable` cos/sin rows and their fill for unscaled and scaled RoPE (`fill_rope_table`, `build_rope_table`),
//! with the default `RopeKnobs` and their error text.
//! Apart from `rope_setup`, which resolves which RoPE the model uses.

use super::{
    ModelRopeKeys, ResolvedRope, RopeKnobError, RopeKnobs, RopeScaling, RopeScalingType, RopeTable, RopeTableError,
    check_n_rot, fmt, rope_yarn_ramp,
};

/// The rows being filled: `rows` rows of `half` entries, starting at position `first_pos`.
#[derive(Clone, Copy)]
struct RowSpan {
    half: usize,
    first_pos: usize,
    rows: usize,
}

/// The number of rows the output buffers hold, refused when they disagree or reach past `i32` positions.
fn fill_rows(half: usize, first_pos: usize, cos_len: usize, sin_len: usize) -> Result<usize, RopeTableError> {
    if cos_len != sin_len || !cos_len.is_multiple_of(half) {
        return Err(RopeTableError::BufferLength);
    }
    let rows = cos_len / half;
    let end = first_pos.checked_add(rows).ok_or(RopeTableError::TooManyPositions(rows))?;
    if i32::try_from(end).is_err() {
        return Err(RopeTableError::TooManyPositions(end));
    }
    Ok(rows)
}

/// The unscaled loop of the Original, verbatim (no mscale multiply).
fn fill_unscaled(inv: &[f64], span: RowSpan, cos_out: &mut [f32], sin_out: &mut [f32]) {
    let RowSpan { half, first_pos, rows } = span;
    for r in 0..rows {
        let p = (first_pos + r) as f64;
        for i in 0..half {
            let ang = p * inv[i];
            cos_out[r * half + i] = ang.cos() as f32;
            sin_out[r * half + i] = ang.sin() as f32;
        }
    }
}

/// The scaled loop: linear interpolation of the angle, the YaRN ramp blend and the magnitude scale.
fn fill_scaled(sc: &RopeScaling, inv: &[f64], span: RowSpan, cos_out: &mut [f32], sin_out: &mut [f32]) {
    let RowSpan { half, first_pos, rows } = span;
    let fs = sc.freq_scale();
    let ms = sc.mscale();
    let cd = sc.corr_dims((2 * half) as i32);
    let correct = sc.ext_factor != 0.0;
    let (low, high) = (cd[0] as f32, cd[1] as f32);
    // the ramp depends on the pair only
    let ramp: Vec<f64> = (0..half).map(|i| f64::from(rope_yarn_ramp(low, high, i as i32)) * sc.ext_factor).collect();
    for r in 0..rows {
        let p = (first_pos + r) as f64;
        for i in 0..half {
            let extrap = p * inv[i];
            let interp = fs * extrap;
            let mut ang = interp;
            if correct {
                ang = interp * (1.0 - ramp[i]) + extrap * ramp[i];
            }
            cos_out[r * half + i] = (ang.cos() * ms) as f32;
            sin_out[r * half + i] = (ang.sin() * ms) as f32;
        }
    }
}

/// Fill rows `first_pos .. first_pos + rows` of the table into `cos_out` / `sin_out`
/// (`rows * n_rot / 2` entries each, row-major like `cos_tab[p * half + i]`).
///
/// Row `p` depends only on `(n_rot, sc, p)`, so a table of any length is a prefix of any longer one.
/// `RopeScalingType::None` takes the Original's unscaled loop verbatim (no mscale multiply).
pub fn fill_rope_table(
    n_rot: usize,
    sc: &RopeScaling,
    first_pos: usize,
    cos_out: &mut [f32],
    sin_out: &mut [f32],
) -> Result<(), RopeTableError> {
    check_n_rot(n_rot)?;
    sc.validate()?;
    let half = n_rot / 2;
    let rows = fill_rows(half, first_pos, cos_out.len(), sin_out.len())?;
    // inv[i] depends only on i: hoisting the pow out of the position loop yields the same value per entry.
    let n_rot_f = n_rot as f64;
    let inv: Vec<f64> = (0..half).map(|i| sc.freq_base.powf(-2.0 * (i as f64) / n_rot_f)).collect();
    let span = RowSpan { half, first_pos, rows };
    if sc.kind == RopeScalingType::None {
        fill_unscaled(&inv, span, cos_out, sin_out);
    } else {
        fill_scaled(sc, &inv, span, cos_out, sin_out);
    }
    Ok(())
}

impl RopeTable {
    pub fn half(&self) -> usize {
        self.n_rot / 2
    }
    pub fn row_cos(&self, pos: usize) -> &[f32] {
        &self.cos[pos * self.half()..(pos + 1) * self.half()]
    }
    pub fn row_sin(&self, pos: usize) -> &[f32] {
        &self.sin[pos * self.half()..(pos + 1) * self.half()]
    }
}

/// `build_rope_table(n_rot, scaling, n_pos, ...)`; `n_pos` up to 524288 (128 MiB for `n_rot` 64) and beyond.
pub fn build_rope_table(n_rot: usize, sc: &RopeScaling, n_pos: usize) -> Result<RopeTable, RopeTableError> {
    check_n_rot(n_rot)?;
    let len = n_pos.checked_mul(n_rot / 2).ok_or(RopeTableError::TooManyPositions(n_pos))?;
    let mut cos = vec![0.0f32; len];
    let mut sin = vec![0.0f32; len];
    fill_rope_table(n_rot, sc, 0, &mut cos, &mut sin)?;
    Ok(RopeTable { n_rot, n_pos, cos, sin })
}

impl Default for RopeKnobs {
    fn default() -> Self {
        Self {
            scaling: None,
            rope_scale: 0.0,
            rope_freq_base: 0.0,
            rope_freq_scale: 0.0,
            yarn_orig_ctx: 0.0,
            yarn_ext_factor: -1.0,
            yarn_attn_factor: 1.0,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
        }
    }
}

impl fmt::Display for RopeKnobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFinite => f.write_str("a rope scaling knob is not a finite number"),
            Self::ScaleBelowOne => f.write_str("--rope-scale must be >= 1 (it extends the context, not shrinks it)"),
            Self::FreqBase => f.write_str("--rope-freq-base must be a base above 1 (0 = the model's)"),
            Self::Knob => f.write_str(concat!(
                "invalid rope scaling knob (--yarn-ext-factor < 0 = auto, ",
                "--yarn-orig-ctx 0 = default, the rest positive)",
            )),
            Self::ModelType(t) => write!(f, "model file carries rope.scaling.type '{t}' - none, linear or yarn only"),
            Self::Invalid(e) => write!(f, "invalid rope scaling configuration: {e}"),
        }
    }
}

impl std::error::Error for RopeKnobError {}

/// The range checks of the `generate.cpp` rope resolution.
fn check_knobs(knobs: &RopeKnobs) -> Result<(), RopeKnobError> {
    let all = [
        knobs.rope_scale,
        knobs.rope_freq_base,
        knobs.rope_freq_scale,
        knobs.yarn_orig_ctx,
        knobs.yarn_ext_factor,
        knobs.yarn_attn_factor,
        knobs.yarn_beta_fast,
        knobs.yarn_beta_slow,
    ];
    if all.iter().any(|v| !v.is_finite()) {
        return Err(RopeKnobError::NotFinite);
    }
    if knobs.rope_scale != 0.0 && knobs.rope_scale < 1.0 {
        return Err(RopeKnobError::ScaleBelowOne);
    }
    if knobs.rope_freq_base != 0.0 && knobs.rope_freq_base <= 1.0 {
        return Err(RopeKnobError::FreqBase);
    }
    if knob_out_of_range(knobs) {
        return Err(RopeKnobError::Knob);
    }
    Ok(())
}

fn knob_out_of_range(knobs: &RopeKnobs) -> bool {
    knobs.rope_freq_scale < 0.0
        || knobs.yarn_orig_ctx < 0.0
        || knobs.yarn_ext_factor < -1.0
        || knobs.yarn_attn_factor <= 0.0
        || knobs.yarn_beta_fast <= 0.0
        || knobs.yarn_beta_slow <= 0.0
}

/// The flag's kind, else the model file's; `None` leaves the default.
fn resolve_kind(knobs: &RopeKnobs, model: &ModelRopeKeys) -> Result<Option<RopeScalingType>, RopeKnobError> {
    if let Some(kind) = knobs.scaling {
        return Ok(Some(kind));
    }
    match model.scaling_type.as_deref().filter(|t| !t.is_empty()) {
        Some(t) => RopeScalingType::parse(t).map(Some).ok_or_else(|| RopeKnobError::ModelType(t.to_owned())),
        None => Ok(None),
    }
}

/// Precedence flag > model file > the current value.
fn pick(flag: Option<f64>, model: Option<f64>, current: f64) -> f64 {
    flag.or(model).unwrap_or(current)
}

/// The configuration the knobs and the model file give before the `none` reset and the validity rule.
fn layered_config(knobs: &RopeKnobs, model: &ModelRopeKeys) -> Result<RopeScaling, RopeKnobError> {
    let mut cfg = RopeScaling::default();
    if let Some(kind) = resolve_kind(knobs, model)? {
        cfg.kind = kind;
    }
    let flag_factor = (knobs.rope_scale > 0.0).then_some(knobs.rope_scale);
    cfg.factor = pick(flag_factor, (model.factor > 1.0).then_some(model.factor), cfg.factor);
    let flag_base = (knobs.rope_freq_base > 0.0).then_some(knobs.rope_freq_base);
    cfg.freq_base = pick(flag_base, (model.freq_base > 1.0).then_some(model.freq_base), cfg.freq_base);
    let flag_orig = (knobs.yarn_orig_ctx > 0.0).then_some(knobs.yarn_orig_ctx);
    cfg.orig_ctx = pick(flag_orig, (model.orig_ctx >= 1.0).then_some(model.orig_ctx), cfg.orig_ctx);
    cfg.freq_scale_in = knobs.rope_freq_scale;
    cfg.ext_factor = if knobs.yarn_ext_factor >= 0.0 {
        knobs.yarn_ext_factor
    } else if cfg.kind == RopeScalingType::YaRN {
        1.0
    } else {
        0.0
    };
    cfg.attn_factor = knobs.yarn_attn_factor;
    cfg.beta_fast = knobs.yarn_beta_fast;
    cfg.beta_slow = knobs.yarn_beta_slow;
    Ok(cfg)
}

/// Port of the `generate.cpp` rope resolution: range checks, then precedence flag > model file > defaults,
/// the `none` reset, and the whole-config validity rule.
pub fn resolve_rope_scaling(knobs: &RopeKnobs, model: &ModelRopeKeys) -> Result<ResolvedRope, RopeKnobError> {
    check_knobs(knobs)?;
    let mut cfg = layered_config(knobs, model)?;
    let mut inert = false;
    if cfg.kind == RopeScalingType::None {
        inert = knobs.rope_scale > 1.0
            || knobs.rope_freq_scale > 0.0
            || knobs.yarn_ext_factor > 0.0
            || knobs.yarn_attn_factor != 1.0;
        let base = cfg.freq_base;
        cfg = RopeScaling { freq_base: base, ..RopeScaling::default() };
    }
    cfg.validate().map_err(RopeKnobError::Invalid)?;
    Ok(ResolvedRope { scaling: cfg, inert_knobs_ignored: inert })
}

/// `setup.py::derived_factor`: final context over the trained one, at least 1.
pub fn derived_factor(ctx: u64, trained: u64) -> f64 {
    (ctx as f64 / trained as f64).max(1.0)
}
