//! Sealed dense draft attention and an immutable, uncommitted K/V candidate.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Error, Result, Stage},
    mtp::{
        DenseKv, MtpFrame, MtpSession, f32_weights, preflight, project, project_attention_output,
        reserve,
    },
    mtp_gr::MtpAttentionRead,
    qsa_index::{
        allocate, binding_error, download, download_bytes, driver_error, release, upload,
        upload_bytes, validate_values,
    },
    session::QwenSession,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};
const N: usize = 2560;
const Q: usize = 24 * 256;
const KV: usize = 2 * 256;
const HALF_CELL: usize = KV * 2;
const WINDOW: usize = 32768;

/// Carries pending K/V only. Attention success cannot commit a draft position.
pub(super) struct MtpAttentionReady {
    frame: MtpFrame,
    output: Box<[f32]>,
    streams: Box<[f32]>,
    inject: [f32; 4],
    pending: DenseKv,
}
pub(super) struct MtpAttentionStage;
// Only the real attention/gate helpers can construct these numeric owners.
// Host readbacks are canonical finite witnesses of these exact buffers.
pub(super) struct MtpGated<'ctx> {
    frame: MtpFrame,
    numeric: RetainedGated<'ctx>,
}
struct RetainedAttended<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
pub(super) struct RetainedGated<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
struct DenseGeometry {
    position: u32,
    width: usize,
    half_bytes: usize,
    scratch: usize,
    device_bytes: usize,
}
type PackedKv = (Box<[u8]>, Box<[u8]>);
type QGate = (Box<[f32]>, Box<[f32]>);
#[cfg(test)]
#[path = "mtp_attention_reuse_gpu.rs"]
mod reuse_gpu_tests;

#[cfg(test)]
mod tests;

mod impl_mtpattentionready;
#[allow(unused_imports)]
pub(super) use impl_mtpattentionready::produce_kv_cell;
mod release_transport_fn;
#[allow(unused_imports)]
use release_transport_fn::release_transport;
#[allow(unused_imports)]
use release_transport_fn::close_transport;
#[allow(unused_imports)]
use release_transport_fn::note_transport;
#[allow(unused_imports)]
use release_transport_fn::upload_transport;
#[allow(unused_imports)]
use release_transport_fn::upload_transport_f32;
#[allow(unused_imports)]
use release_transport_fn::attend_retained;
#[allow(unused_imports)]
use release_transport_fn::attend_ring_retained;
#[allow(unused_imports)]
use release_transport_fn::gate_retained;
#[allow(unused_imports)]
use release_transport_fn::attention_driver_error;
mod geometry_fn;
#[allow(unused_imports)]
use geometry_fn::geometry;
#[allow(unused_imports)]
use geometry_fn::validate_window;
#[allow(unused_imports)]
use geometry_fn::norm_rope;
#[allow(unused_imports)]
use geometry_fn::pack_kv;
#[allow(unused_imports)]
use geometry_fn::split;
#[allow(unused_imports)]
use geometry_fn::attend;
#[allow(unused_imports)]
use geometry_fn::apply_gate;
