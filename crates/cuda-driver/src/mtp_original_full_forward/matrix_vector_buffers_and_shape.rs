//! Defines `MatVecBuffers`, `MatVecShape`.
//! Split out of `full_forward` to keep its files under the line limit.

use super::{
    CHUNKS, DeviceBuffer, DraftKvPolicy, Error, F, ForwardPrefix, FullCommand, LaunchShape, NativeHeadDispatch,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, Result, SCRATCH_FLOATS, SamplerParams,
    TAIL_FLAGS, daily_mtp, fixed_entry, head_dispatch, mmvf_block, push, symbols, validate_scalar_prefix,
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

#[path = "matrix_vector_buffers_and_shape/full_forward_final_gr_stages.rs"]
mod full_forward_final_gr_stages;
#[path = "matrix_vector_buffers_and_shape/full_forward_finite_tail_mlp_gr.rs"]
mod full_forward_finite_tail_mlp_gr;
#[path = "matrix_vector_buffers_and_shape/full_forward_moe_block_plan.rs"]
mod full_forward_moe_block_plan;
#[path = "matrix_vector_buffers_and_shape/original_mtp_full_forward.rs"]
mod original_mtp_full_forward;
