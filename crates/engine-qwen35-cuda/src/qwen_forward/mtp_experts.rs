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
pub(super) mod fixed_workspace;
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
use mtp_expert_transport::ExpertWeights;
/// Lossless byte layout only: Q2_0[half2,codes16] into separate source planes.
struct S2Tile {
    codes: Vec<u8>,
    scales: Vec<u8>,
}
#[cfg(test)]
mod tests;

mod mtp_block;
use mtp_block::moe_driver_error;
use mtp_block::validate_route;
mod routed_and_shared_experts;
#[cfg(test)]
use routed_and_shared_experts::down_tile;
#[cfg(test)]
use routed_and_shared_experts::gate_up_tile;
use routed_and_shared_experts::route;
mod append_row;
use append_row::append_row;
