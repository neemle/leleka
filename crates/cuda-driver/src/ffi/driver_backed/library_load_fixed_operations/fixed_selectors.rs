//! The sealed PTX image and the C entry name of a fixed operation, one exhaustive match per group of operations.

use super::{
    COMMON_QUANTIZER_PTX, Error, FIXED_PTX, FixedOperation, MATVEC_PTX, Q5_K_PTX, Q6_K_PTX, Result, projection_entry,
    projection_ptx,
};

/// The sealed PTX image of a fixed operation.
pub(super) fn fixed_ptx(operation: FixedOperation) -> Result<&'static [u8]> {
    Ok(match operation {
        FixedOperation::Projection(kind) => projection_ptx(kind).ok_or(Error::UnsupportedProjection)?,
        FixedOperation::VectorAdd => FIXED_PTX,
        FixedOperation::GrReadFinite => concat!(include_str!("../../../gr_read_guard.ptx"), "\0").as_bytes(),
        FixedOperation::Matvec => MATVEC_PTX,
        FixedOperation::Q5K | FixedOperation::Q5KQuantize | FixedOperation::Q5KProject => Q5_K_PTX,
        FixedOperation::Q6K | FixedOperation::Q6KQuantize | FixedOperation::Q6KProject => Q6_K_PTX,
        grouped => grouped_ptx(grouped)?,
    })
}

/// The PTX of the common quantizer and the first grouped MoE kernels.
fn grouped_ptx(operation: FixedOperation) -> Result<&'static [u8]> {
    Ok(match operation {
        FixedOperation::CommonQuantize => COMMON_QUANTIZER_PTX,
        FixedOperation::GroupedSwiglu => concat!(include_str!("../../../moe_group_swiglu.ptx"), "\0").as_bytes(),
        FixedOperation::GroupedDownIq4 => concat!(include_str!("../../../moe_group_down_iq4_nl.ptx"), "\0").as_bytes(),
        FixedOperation::GroupedDownQ2 => concat!(include_str!("../../../moe_group_down_q2_0.ptx"), "\0").as_bytes(),
        FixedOperation::GroupedIq3 => concat!(include_str!("../../../moe_group_iq3_xxs.ptx"), "\0").as_bytes(),
        other => grouped_iq_ptx(other)?,
    })
}

/// The PTX of the remaining grouped MoE kernels; every operation with a PTX of another group is named here so that a
/// new operation cannot be left out of all of the matches.
fn grouped_iq_ptx(operation: FixedOperation) -> Result<&'static [u8]> {
    Ok(match operation {
        FixedOperation::GroupedIq2 => concat!(include_str!("../../../moe_group_iq2_s.ptx"), "\0").as_bytes(),
        FixedOperation::GroupedIq3S => concat!(include_str!("../../../moe_group_iq3_s.ptx"), "\0").as_bytes(),
        FixedOperation::GroupedIq4Xs => concat!(include_str!("../../../moe_group_iq4_xs.ptx"), "\0").as_bytes(),
        FixedOperation::GroupedIq3SNc4 => concat!(include_str!("../../../moe_group_iq3_s_nc4.ptx"), "\0").as_bytes(),
        FixedOperation::GroupedIq4XsNc4 => concat!(include_str!("../../../moe_group_iq4_xs_nc4.ptx"), "\0").as_bytes(),
        FixedOperation::CommonQuantize
        | FixedOperation::GroupedSwiglu
        | FixedOperation::GroupedDownIq4
        | FixedOperation::GroupedDownQ2
        | FixedOperation::GroupedIq3
        | FixedOperation::Projection(_)
        | FixedOperation::VectorAdd
        | FixedOperation::GrReadFinite
        | FixedOperation::Matvec
        | FixedOperation::Q5K
        | FixedOperation::Q5KQuantize
        | FixedOperation::Q5KProject
        | FixedOperation::Q6K
        | FixedOperation::Q6KQuantize
        | FixedOperation::Q6KProject => return Err(Error::InvalidDriverValue("fixed PTX group")),
    })
}

/// The fixed C entry name of an operation; the Q5_K / Q6_K family selectors name no entry of their own.
pub(super) fn fixed_entry(operation: FixedOperation) -> Result<&'static std::ffi::CStr> {
    Ok(match operation {
        FixedOperation::Projection(kind) => projection_entry(kind),
        FixedOperation::VectorAdd => c"leleka_vector_add_f32",
        FixedOperation::GrReadFinite => c"leleka_gr_read_finite",
        FixedOperation::Matvec => c"leleka_matvec_f32",
        other => quantized_entry(other)?,
    })
}

/// The entries of the Q5_K / Q6_K families.
fn quantized_entry(operation: FixedOperation) -> Result<&'static std::ffi::CStr> {
    Ok(match operation {
        FixedOperation::Q5K => return Err(Error::InvalidDriverValue("fixed Q5_K entry selector")),
        FixedOperation::Q5KQuantize => c"leleka_quantize_q8_1",
        FixedOperation::Q5KProject => c"leleka_q5_k_q8_1",
        FixedOperation::Q6K => return Err(Error::InvalidDriverValue("fixed Q6_K entry selector")),
        FixedOperation::Q6KQuantize => c"leleka_quantize_q8_1",
        FixedOperation::Q6KProject => c"leleka_q6_k_q8_1",
        other => grouped_entry(other)?,
    })
}

/// The entries of the common quantizer and the first grouped MoE kernels.
fn grouped_entry(operation: FixedOperation) -> Result<&'static std::ffi::CStr> {
    Ok(match operation {
        FixedOperation::CommonQuantize => c"leleka_quantize_q8_1",
        FixedOperation::GroupedSwiglu => c"leleka_moe_swiglu_f32_columns",
        FixedOperation::GroupedDownIq4 => c"leleka_iq4_nl_q8_1_routed_columns",
        FixedOperation::GroupedDownQ2 => c"leleka_q2_0_q8_1_routed_columns",
        FixedOperation::GroupedIq3 => c"leleka_iq3_xxs_q8_1_routed_columns",
        other => grouped_iq_entry(other)?,
    })
}

/// The entries of the remaining grouped MoE kernels; the operations of the other groups are named here.
fn grouped_iq_entry(operation: FixedOperation) -> Result<&'static std::ffi::CStr> {
    Ok(match operation {
        FixedOperation::GroupedIq2 => c"leleka_iq2_s_q8_1_routed_columns",
        FixedOperation::GroupedIq3S => c"leleka_iq3_s_q8_1_routed_columns",
        FixedOperation::GroupedIq4Xs => c"leleka_iq4_xs_q8_1_routed_columns",
        FixedOperation::GroupedIq3SNc4 => c"leleka_iq3_s_q8_1_routed_columns_nc4",
        FixedOperation::GroupedIq4XsNc4 => c"leleka_iq4_xs_q8_1_routed_columns_nc4",
        FixedOperation::Projection(_)
        | FixedOperation::VectorAdd
        | FixedOperation::GrReadFinite
        | FixedOperation::Matvec
        | FixedOperation::Q5K
        | FixedOperation::Q5KQuantize
        | FixedOperation::Q5KProject
        | FixedOperation::Q6K
        | FixedOperation::Q6KQuantize
        | FixedOperation::Q6KProject
        | FixedOperation::CommonQuantize
        | FixedOperation::GroupedSwiglu
        | FixedOperation::GroupedDownIq4
        | FixedOperation::GroupedDownQ2
        | FixedOperation::GroupedIq3 => return Err(Error::InvalidDriverValue("fixed entry group")),
    })
}
