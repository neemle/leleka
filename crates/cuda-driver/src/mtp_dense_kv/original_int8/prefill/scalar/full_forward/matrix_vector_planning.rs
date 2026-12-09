//! Root of the matrix-vector planning helpers of the full forward: the MatVecBuffers and MatVecShape descriptors
//! shared by the final-GR, finite-tail and MoE block planners in its submodules.

use super::{
    CHUNKS, DeviceBuffer, DraftKvPolicy, Error, F, ForwardPrefix, FullCommand, LaunchShape, NativeHeadDispatch,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, Result, SCRATCH_FLOATS, SamplerParams,
    TAIL_FLAGS, daily_mtp, fixed_entry, mmvf_block, push, symbols, validate_scalar_prefix,
};

/// Device addresses of one matrix-vector product launch: the weight matrix, the input vector and the output vector.
#[derive(Clone, Copy)]
pub(super) struct MatVecBuffers {
    weights: u64,
    input: u64,
    output: u64,
}

/// Size of one matrix-vector product: the input columns and the output rows.
#[derive(Clone, Copy)]
pub(super) struct MatVecShape {
    columns: usize,
    rows: usize,
}

mod full_forward_expert_plan;
mod full_forward_final_gr_stages;
mod full_forward_finite_tail_mlp_gr;
mod full_forward_moe_block_plan;
mod original_mtp_full_forward;
mod step_extents;
pub(super) use step_extents::StepExtents;
