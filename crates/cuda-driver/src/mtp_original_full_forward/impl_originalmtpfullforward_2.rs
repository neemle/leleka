//! Moved out of the parent module by STRA-338: impl OriginalMtpFullForward.

#[allow(unused_imports)]
use super::*;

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

#[path = "impl_originalmtpfullforward_2/impl_originalmtpfullforward.rs"]
mod impl_originalmtpfullforward;
#[path = "impl_originalmtpfullforward_2/impl_originalmtpfullforward_2_2.rs"]
mod impl_originalmtpfullforward_2_2;
#[path = "impl_originalmtpfullforward_2/impl_originalmtpfullforward_3.rs"]
mod impl_originalmtpfullforward_3;
#[path = "impl_originalmtpfullforward_2/impl_originalmtpfullforward_4.rs"]
mod impl_originalmtpfullforward_4;
