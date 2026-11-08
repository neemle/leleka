//! Sealed dense draft attention and an immutable, uncommitted K/V candidate.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Error, Result, Stage},
    mtp::{DenseKv, MtpFrame, MtpSession, f32_weights, preflight, project, project_attention_output, reserve},
    mtp_gr::MtpAttentionRead,
    qsa_index::{
        allocate, binding_error, download, download_bytes, driver_error, release, upload, upload_bytes, validate_values,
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
/// The half-precision key and value bytes of one dense attention window.
#[derive(Clone, Copy)]
struct KvWindow<'a> {
    keys: &'a [u8],
    values: &'a [u8],
}
/// What the actor's bounded K/V ring transport reads instead of an uploaded window: the binding, the weight cache,
/// the pending dense K/V of the candidate and its frame.
#[derive(Clone, Copy)]
struct RingSource<'a, 'x> {
    binding: &'a ModelBinding,
    cache: &'a MoeWeightCache<'x>,
    pending: &'a DenseKv,
    frame: &'a MtpFrame,
}
/// A norm weight: its host values and the resident device copy of them.
#[derive(Clone, Copy)]
struct NormGamma<'a, 'd> {
    host: &'a [f32],
    device: &'a DeviceBuffer<'d>,
}
/// The model binding, target session and weight cache one MTP draft step reads.
#[derive(Clone, Copy)]
pub(super) struct MtpStepOwners<'a, 'd, 'x> {
    pub(super) binding: &'a ModelBinding,
    pub(super) session: &'a QwenSession<'d>,
    pub(super) cache: &'a MoeWeightCache<'x>,
}
type PackedKv = (Box<[u8]>, Box<[u8]>);
type QGate = (Box<[f32]>, Box<[f32]>);
#[cfg(test)]
#[path = "mtp_attention_reuse_gpu.rs"]
mod reuse_gpu_tests;

#[cfg(test)]
mod tests;

mod attention_stage;
#[allow(unused_imports)]
pub(super) use attention_stage::produce_kv_cell;
mod attention_transport;
#[allow(unused_imports)]
use attention_transport::attend_retained;
#[allow(unused_imports)]
use attention_transport::attend_ring_retained;
#[allow(unused_imports)]
use attention_transport::attention_driver_error;
#[allow(unused_imports)]
use attention_transport::close_transport;
#[allow(unused_imports)]
use attention_transport::gate_retained;
#[allow(unused_imports)]
use attention_transport::note_transport;
#[allow(unused_imports)]
use attention_transport::release_transport;
#[allow(unused_imports)]
use attention_transport::upload_transport;
#[allow(unused_imports)]
use attention_transport::upload_transport_f32;
mod dense_geometry;
#[allow(unused_imports)]
use dense_geometry::apply_gate;
#[allow(unused_imports)]
use dense_geometry::attend;
#[allow(unused_imports)]
use dense_geometry::geometry;
#[allow(unused_imports)]
use dense_geometry::norm_rope;
#[allow(unused_imports)]
use dense_geometry::pack_kv;
#[allow(unused_imports)]
use dense_geometry::split;
#[allow(unused_imports)]
use dense_geometry::validate_window;
