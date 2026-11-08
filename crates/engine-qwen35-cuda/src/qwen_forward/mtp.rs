//! Sealed single-token MTP producer seams. No metadata-only readiness.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Dimension, Error, Position, Result, Stage, TokenId},
    executor::{PrefillStepProduct, TargetStepProduct},
    qsa_index::{allocate, binding_error, download, driver_error, release, upload, validate_values},
    session::{QwenSession, TargetStepOrigin},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::{Bf16ProjectionShape, Context, DenseFormat, DeviceBuffer, ProjectionKind, ProjectionSpec};
use std::{cell::Cell, rc::Rc};
#[path = "mtp_kv_only.rs"]
mod kv_only;
#[path = "mtp_state.rs"]
mod state;
pub(super) use kv_only::produce_chunk_kv_only;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use state::MtpChunkNumericSnapshot;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use state::PrefixDraftSnapshot;
pub(super) use state::{ChunkModel, DenseKv, MtpChunkStage, MtpKvPrefill, MtpSession, ReadyMtpKvPrefill};
pub(in crate::qwen_forward) use state::{MtpCheckpoint, RetainedFirstSeed};

/// Created only from a successful current target product or a checked draft
/// successor. Reset/rewind invalidates every prior branch capability.
#[derive(Clone)]
pub(super) struct MtpFrame {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    origin: TargetStepOrigin,
    epoch: Rc<Cell<u64>>,
    generation: u64,
    depth: u8,
}
pub(super) struct MtpInput {
    frame: MtpFrame,
    streams: Box<[f32]>,
}
/// The target step product a draft input extends together with the known next token it is conditioned on.
pub(crate) struct KnownNext<'a, P> {
    pub(crate) source: &'a P,
    pub(crate) next_token: TokenId,
}
/// The target session and the draft session that one MTP draft step advances together.
pub(super) struct StepSessions<'a, 'driver, 'draft> {
    pub(super) target: &'a mut QwenSession<'driver>,
    pub(super) draft: &'draft mut MtpSession,
}
/// A completed draft with its exact post-MLP residual. Only this composer can
/// publish draft state after the reused main output head finishes successfully.
pub(super) struct MtpStepProduct {
    frame: MtpFrame,
    predicted: TokenId,
    streams: Box<[f32]>,
}
/// Final MTP native mixer alone can construct this finite producer. The main
/// output head consumes it without running target GR again.
pub(super) struct MtpFinalMixed {
    frame: MtpFrame,
    values: Box<[f32]>,
}

mod impl_mtpframe;
#[allow(unused_imports)]
use impl_mtpframe::input_refusal;
#[allow(unused_imports)]
use impl_mtpframe::queued_fc_shape;
mod step_fn;
#[allow(unused_imports)]
pub(super) use step_fn::f32_weights;
#[allow(unused_imports)]
use step_fn::norm;
#[allow(unused_imports)]
pub(super) use step_fn::preflight;
#[allow(unused_imports)]
pub(super) use step_fn::project;
#[allow(unused_imports)]
pub(super) use step_fn::project_attention_output;
#[allow(unused_imports)]
pub(super) use step_fn::reserve;
#[allow(unused_imports)]
pub(super) use step_fn::step;
#[allow(unused_imports)]
use step_fn::step_core;
#[allow(unused_imports)]
pub(super) use step_fn::warm_chunk_row;
#[allow(unused_imports)]
pub(super) use step_fn::warm_step;
mod project_attention_out_numeric_fn;
#[allow(unused_imports)]
pub(super) use project_attention_out_numeric_fn::project_attention_out_numeric;
