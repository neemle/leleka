//! Resolving the RoPE configuration at setup (`setup_resolve_rope`) and the text of `SetupRopeError`.
//! Apart from `rope_table`, which only fills the table once the configuration is chosen.

use super::{RopeScalingType, SetupRopeError, derived_factor, fmt};

impl fmt::Display for SetupRopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ScaleWithoutMethod => f.write_str(concat!(
                "--rope-scale needs --rope-scaling linear or yarn ",
                "(the chosen context fits the trained range, so there is nothing to scale)",
            )),
            Self::NoneBeyondTrained => f.write_str(concat!(
                "the context is past the model's trained range and --rope-scaling none keeps the stock angles there; ",
                "pick yarn or linear, or lower the context",
            )),
        }
    }
}

impl std::error::Error for SetupRopeError {}

/// `setup.py::resolve_rope(ctx, scaling, scale, trained)`: `(scaling, scale)` for the context actually served;
/// `None` means "no scaling flags" (the stock model). `scaling = None` is the omitted flag.
pub fn setup_resolve_rope(
    ctx: u64,
    scaling: Option<RopeScalingType>,
    scale: Option<f64>,
    trained: u64,
) -> Result<Option<(RopeScalingType, f64)>, SetupRopeError> {
    let none_or_absent = matches!(scaling, None | Some(RopeScalingType::None));
    if ctx <= trained {
        if scale.is_some() && none_or_absent {
            return Err(SetupRopeError::ScaleWithoutMethod);
        }
        if none_or_absent {
            return Ok(None);
        }
        let kind = scaling.unwrap_or(RopeScalingType::YaRN);
        return Ok(Some((kind, scale.unwrap_or_else(|| derived_factor(ctx, trained)))));
    }
    if scaling == Some(RopeScalingType::None) {
        return Err(SetupRopeError::NoneBeyondTrained);
    }
    Ok(Some((scaling.unwrap_or(RopeScalingType::YaRN), scale.unwrap_or_else(|| derived_factor(ctx, trained)))))
}
