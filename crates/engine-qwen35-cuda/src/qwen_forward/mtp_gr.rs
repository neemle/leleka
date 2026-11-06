//! Private pending MTP GR products. Fused read uses its ordinary CUDA profile;
//! the final mixer uses the separately selected native MMVF profile.
//! Original MIT Strata fused_gr.cu SHA6a5547c0c58e41e964898a6b70b9a6cda8c3c3bd3462878eb732e6156dd14899.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Error, Result, Stage},
    mtp::{MtpFinalMixed, MtpFrame, MtpInput, f32_weights, preflight, project, reserve},
    mtp_attention::MtpAttentionReady,
    mtp_experts::MtpBlock,
    qsa_index::{
        allocate, binding_error, download, driver_error as shared_driver_error, release, upload,
        validate_values,
    },
    session::QwenSession,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::Context;
use std::{cell::Cell, rc::Rc};
#[path = "mtp_final_transport.rs"]
mod mtp_final_transport;

const N: usize = 2560;
const STREAMS: usize = 4 * N;
const H: usize = 320;
const FUSED_PEAK: usize = 14 * 1024 * 1024;
const FINAL_PEAK: usize = 2 * 1024 * 1024;

/// Constructed only after the attention fused pair and finite readback.
pub(super) struct MtpAttentionRead {
    frame: MtpFrame,
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: Box<[f32]>,
}
/// Separate R' from the attention write, and newly computed MLP injection.
/// This does not commit target or draft session state.
pub(super) struct MtpMlpReady {
    frame: MtpFrame,
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: Box<[f32]>,
}

/// Completed draft residual and its final head input remain one frame-bound
/// pending product. The coordinator publishes these with pending dense KV.
pub(super) struct MtpDraftFinal {
    mixed: MtpFinalMixed,
    streams: Box<[f32]>,
}

enum Read<'a> {
    Attention,
    Mlp { block: &'a [f32], inject: &'a [f32] },
}
struct Candidate {
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: Box<[f32]>,
}

mod driver_error_fn;
#[allow(unused_imports)]
use driver_error_fn::driver_error;
#[allow(unused_imports)]
pub(super) use driver_error_fn::attention_read;
#[allow(unused_imports)]
pub(super) use driver_error_fn::mlp_read;
#[allow(unused_imports)]
use driver_error_fn::admit_role;
#[allow(unused_imports)]
use driver_error_fn::fused;
mod finalize_fn;
#[allow(unused_imports)]
pub(super) use finalize_fn::finalize;
#[allow(unused_imports)]
use finalize_fn::finalize_legacy;
#[allow(unused_imports)]
use finalize_fn::inject_residual;
#[allow(unused_imports)]
use finalize_fn::down_silu;
#[allow(unused_imports)]
use finalize_fn::final_gate;
