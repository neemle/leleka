//! Sealed MTP routed/shared experts; no generic Q2 projection or CPU forward.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Error, Result, Stage},
    mtp::{MtpFrame, preflight, project, reserve},
    mtp_gr::MtpMlpReady,
    qsa_index::{allocate, binding_error, download, download_bytes, driver_error, release, upload, validate_values},
    session::QwenSession,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};
#[path = "mtp_expert_workspace.rs"]
pub(super) mod fixed_workspace;
#[path = "mtp_expert_transport.rs"]
mod mtp_expert_transport;
const N: usize = 2560;
const FF: usize = 640;
const K: usize = 10;
const DEVICE_PEAK: usize = 512 * 1024;

/// Only the completed finite expert path can construct this pending block.
pub(super) struct MtpBlock {
    frame: MtpFrame,
    output: Box<[f32]>,
}
pub(super) struct MtpExpertStage;
/// The model-side handles one MTP expert invocation runs against.
#[derive(Clone, Copy)]
struct Bound<'a, 'c, 's, 'k> {
    context: &'a Context<'c>,
    binding: &'a ModelBinding,
    session: &'a QwenSession<'s>,
    cache: &'a MoeWeightCache<'k>,
}
/// The device-side expert bank and the four dense shared-expert matrices.
struct BoundWeights<'a, 'k> {
    bank: &'a DeviceBuffer<'k>,
    shared: [&'a DeviceBuffer<'k>; 4],
}
/// Lossless byte layout only: Q2_0[half2,codes16] into separate source planes.
struct S2Tile {
    codes: Vec<u8>,
    scales: Vec<u8>,
}
#[cfg(test)]
mod tests;

mod impl_mtpblock;
#[allow(unused_imports)]
use impl_mtpblock::admit_input;
#[allow(unused_imports)]
use impl_mtpblock::compose_bound;
#[allow(unused_imports)]
use impl_mtpblock::moe_driver_error;
#[allow(unused_imports)]
use impl_mtpblock::route_mixed;
#[allow(unused_imports)]
use impl_mtpblock::validate_route;
mod route_fn;
#[allow(unused_imports)]
use route_fn::combine_uploaded;
#[allow(unused_imports)]
use route_fn::compose;
#[allow(unused_imports)]
use route_fn::down_tile;
#[allow(unused_imports)]
use route_fn::gate_up_tile;
#[allow(unused_imports)]
use route_fn::route;
#[allow(unused_imports)]
use route_fn::routed;
#[allow(unused_imports)]
use route_fn::routed_down;
#[allow(unused_imports)]
use route_fn::routed_hidden;
#[allow(unused_imports)]
use route_fn::routed_parts;
#[allow(unused_imports)]
use route_fn::scale_shared;
#[allow(unused_imports)]
use route_fn::shared;
#[allow(unused_imports)]
use route_fn::shared_hidden;
mod append_row_fn;
#[allow(unused_imports)]
use append_row_fn::append_row;
