//! RoPE scaling (none / linear / YaRN) and the host-side cos/sin table builder.
//!
//! Literal port of the Original (pinned Strata under `engine/strata/`):
//! - `include/strata/kernels/rope_scaling.hpp` (`RopeScaling`, `rope_yarn_ramp`, `rope_scaled_angle`,
//!   `rope_scaling_invalid`, `RopeKernelArgs`),
//! - `src/kernels/cuda/rope.cu` (`build_rope_table`, both overloads),
//! - `src/program/generate.cpp` ~1619-1660 and ~1795-1900 (CLI/model-file knob resolution).
//!
//! The arithmetic order is the Original's, expression by expression: float64 throughout for the table
//! (`inv`, then `ang`, then cos/sin, then one cast to f32), float32 for the ramp and for the analytic path.
//! There is deliberately no fused multiply-add: Rust never contracts, and the golden fixtures are generated
//! with `-ffp-contract=off` (an engine host build that contracts, e.g. aarch64 GCC defaults, can differ in
//! individual YaRN entries; see `docs/rope-and-memory-plan.md`).
//!
//! The only libm-dependent operations are `pow`, `cos`, `sin`, `log` (f64) and `cosf`, `sinf`, `logf` (f32).
//! On macOS Rust and the Original call the same system libm, so the golden comparison is bit-exact; on other
//! libms the tests fall back to a bounded ULP tolerance (see `tests/rope_plan_golden.rs`).
//!
//! Nothing here touches the GPU. Whether the CUDA kernels consume these tables is open.

use std::f64::consts::PI;
use std::fmt;

/// Largest context the charter and `setup.py` (`CONTEXTS`) reach. Builders accept more; policy refuses more.
pub const MAX_CHARTER_CONTEXT: u64 = 524_288;
/// The context the model was trained over (`RopeScaling::orig_ctx` default, `setup.py` `trained`).
pub const TRAINED_CONTEXT: u64 = 262_144;
/// `qsa_freq_base()` in the Original.
pub const DEFAULT_FREQ_BASE: f64 = 1e7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeScalingType {
    None,
    Linear,
    YaRN,
}

/// The float32 constants the analytic rotation kernels take. Defaults are the identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeKernelArgs {
    pub freq_scale: f32,
    pub corr_low: f32,
    pub corr_high: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
}

/// Why a resolved configuration is unusable. `reason()` is the Original's exact message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeScalingError {
    FreqBase,
    Factor,
    FreqScaleIn,
    ResolvedFreqScale,
    OrigCtx,
    ExtFactor,
    AttnFactor,
    Betas,
    Mscale,
}

/// The one rope configuration. `Default` is exactly today's engine: freq_scale 1, mscale 1, no correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeScaling {
    pub kind: RopeScalingType,
    /// `rope.freq_base`.
    pub freq_base: f64,
    /// `--rope-scale`: how far past the trained context the run goes.
    pub factor: f64,
    /// `--rope-freq-scale`: the raw ggml knob; 0 = 1/factor.
    pub freq_scale_in: f64,
    /// `--yarn-orig-ctx`: the context the model was trained over.
    pub orig_ctx: f64,
    /// `--yarn-ext-factor`: correction depth; 0 = off, 1 = full YaRN.
    pub ext_factor: f64,
    /// `--yarn-attn-factor`: extra magnitude scale.
    pub attn_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

/// Why a table could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeTableError {
    Config(RopeScalingError),
    /// `n_rot` must be even and non-zero (NEOX pairs) and fit `i32`.
    NRot(usize),
    /// `n_pos` exceeds the Original's `int max_pos` or the table size overflows.
    TooManyPositions(usize),
    /// Output slice lengths do not match `rows * n_rot / 2`.
    BufferLength,
}

/// A full `[n_pos][n_rot / 2]` cos/sin table, the layout `build_rope_table` fills and `session_init` uploads.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTable {
    pub n_rot: usize,
    pub n_pos: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

// ------------------------------------------------------------------------------------------------
// Knob resolution (generate.cpp): explicit flag over model-file keys over struct defaults.
// ------------------------------------------------------------------------------------------------

/// The CLI knob family. `0` means "flag absent" for the scale/base/orig-ctx/freq-scale knobs, `< 0` for
/// `yarn_ext_factor` (auto: 1 for yarn, 0 otherwise), and `None` for the type, exactly as `Options` in
/// `generate.cpp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeKnobs {
    pub scaling: Option<RopeScalingType>,
    pub rope_scale: f64,
    pub rope_freq_base: f64,
    pub rope_freq_scale: f64,
    pub yarn_orig_ctx: f64,
    pub yarn_ext_factor: f64,
    pub yarn_attn_factor: f64,
    pub yarn_beta_fast: f64,
    pub yarn_beta_slow: f64,
}

/// The model file's rope keys (`qwen4exp.rope.*`); `0` / `None` = absent. The shipped artifact carries none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelRopeKeys {
    pub freq_base: f64,
    pub scaling_type: Option<String>,
    pub factor: f64,
    pub orig_ctx: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RopeKnobError {
    /// "a rope scaling knob is not a finite number"
    NotFinite,
    /// "--rope-scale must be >= 1"
    ScaleBelowOne,
    /// "--rope-freq-base must be a base above 1 (0 = the model's)"
    FreqBase,
    /// "invalid rope scaling knob"
    Knob,
    /// the model file carries a `rope.scaling.type` other than none/linear/yarn
    ModelType(String),
    /// the resolved configuration fails `validate`
    Invalid(RopeScalingError),
}

/// A resolved configuration and whether the `none` branch dropped explicit knobs
/// (the Original prints "no rope scaling is active, so ... have no effect").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedRope {
    pub scaling: RopeScaling,
    pub inert_knobs_ignored: bool,
}

/// Why `setup.py::resolve_rope` refuses a combination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupRopeError {
    /// `--rope-scale` with no method inside the trained range: nothing to scale.
    ScaleWithoutMethod,
    /// `--rope-scaling none` past the trained range: the stock angles are out of spec there.
    NoneBeyondTrained,
}

#[cfg(test)]
mod tests;

mod rope_scaling_type;
#[allow(unused_imports)]
pub use rope_scaling_type::*;
mod fill_rope_table;
#[allow(unused_imports)]
pub use fill_rope_table::*;
mod setup_rope_error_display_error;
#[allow(unused_imports)]
pub use setup_rope_error_display_error::*;
