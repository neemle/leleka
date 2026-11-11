//! Fixed GR admission seam. CUDA math candidates live in gr_fixed.ptx; the
//! stage stays closed until qualified dispatch and intermediate validation land.
#![allow(dead_code)]

use super::contract::{Dimension, Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::input::PleReady;
use super::session::QwenStepTxn;
pub(crate) use crate::model_binding::qwen4exp_input::GrRole;
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrWeights, InputBindingError, ModelBinding};
use leleka_cuda_driver::{Context, DeviceBuffer, Error as DriverError};
use std::{
    cell::{Cell, RefCell, RefMut},
    rc::Rc,
};

// Complete worst-case device charge: both BF16 matrices, norm and residual,
// every disjoint intermediate, injection matrix, and four injection scalars.
const READ_DEVICE_BYTES: usize =
    2 * 10240 * 320 * 2 + 5 * 10240 * 4 + 2 * 320 * 4 + 2560 * 4 + 4 * 10240 * 2 + 4 * 4 + 4;

// Fixed disjoint outputs are charged once before lazy MoE growth. Their
// contents are never a ready-result cache: the complete queued chain rewrites
// every active byte before any successful read publishes host capabilities.
const GR_OUTPUT_BYTES: [usize; 6] = [40960, 1280, 1280, 40960, 40960, 10240];
const GR_OUTPUT_DEVICE_BYTES: usize = 135680;
const GR_INJECT_BYTES: [usize; 4] = [16, 10240, 16, 40960];
const GR_OWNED_DEVICE_BYTES: usize = 40960 + GR_OUTPUT_DEVICE_BYTES + 51232;

// Closed diagnostic labels contain no tensor, request or artifact data.
#[derive(Debug)]
enum GrPhase {
    Inputs,
    Weights,
    QueuedRead,
    Norm,
    Down,
    Silu,
    Up,
    GateProducts,
    GateMixed,
    InjectProjection,
}

struct ReadCandidate {
    mixed: Box<[f32]>,
    inject: Option<[f32; 4]>,
}

// One eagerly charged actor-owned slot. It is immutable while leased to a
// GR read and is fully overwritten before the next lease can use its bytes.
pub(super) struct GrScratch<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    residual: Option<DeviceBuffer<'ctx>>,
    outputs: Option<RefCell<[DeviceBuffer<'ctx>; 6]>>,
    read_inject: Option<RefCell<DeviceBuffer<'ctx>>>,
    injection: Option<RefCell<[DeviceBuffer<'ctx>; 3]>>,
    failed: Rc<Cell<bool>>,
}

// The host capability stays unchanged for every downstream stage. The private
// exclusive lease couples its exact original bytes to one matching injection.
pub(super) struct GrRead<'cache, 'ctx> {
    ready: ResidualReady,
    scratch: Option<RefMut<'cache, GrScratch<'ctx>>>,
    injected: bool,
}

pub(super) struct ResidualReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    role: GrRole,
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: [f32; 4],
}

pub(super) struct InjectedResidual {
    identity: TokenLayer,
    binding: BindingIdentity,
    role: GrRole,
    streams: Box<[f32]>,
}

pub(crate) struct GrStage;

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "gr_residual_reuse_gpu.rs"]
mod gr_residual_reuse_gpu;

#[path = "gr_batch_chunk.rs"]
mod batch_chunk;
pub(in crate::qwen_forward) use batch_chunk::GrBatchRow;
pub(in crate::qwen_forward) use batch_chunk::GrMicroAttentionBlock as GrMicroBlock;
pub(in crate::qwen_forward) use batch_chunk::{
    GrMicroAttention, GrMicroAttentionBank, GrMicroAttentionBlock, GrMicroInput, MicroBlockRequest,
};

#[path = "gr_attention_chunk.rs"]
mod attention_chunk;
pub(in crate::qwen_forward) use attention_chunk::DetachedGrRead;

#[path = "gr_retained_handoff.rs"]
mod retained_handoff;
pub(in crate::qwen_forward) use retained_handoff::AttentionBlockOutput;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod output_workspace_gpu;

mod diagnose;
#[allow(unused_imports)]
use diagnose::diagnose;
#[allow(unused_imports)]
use diagnose::diagnose_extrema;
mod gr_stage;
mod read_cuda;
mod residual_ready;
#[allow(unused_imports)]
use read_cuda::read_cuda;
mod read_cached_cuda;
#[allow(unused_imports)]
use read_cached_cuda::admit_budget;
#[allow(unused_imports)]
use read_cached_cuda::copy_cached_f32;
#[allow(unused_imports)]
use read_cached_cuda::inject_cached_cuda;
#[allow(unused_imports)]
use read_cached_cuda::read_cached_cuda;
#[allow(unused_imports)]
use read_cached_cuda::release_all;
#[allow(unused_imports)]
use read_cached_cuda::upload_bf16;
#[allow(unused_imports)]
use read_cached_cuda::upload_cached_f32;
#[allow(unused_imports)]
use read_cached_cuda::upload_f32;
mod download_f32;
#[allow(unused_imports)]
use download_f32::binding_error;
#[allow(unused_imports)]
use download_f32::download_f32;
#[allow(unused_imports)]
use download_f32::driver_error;
#[allow(unused_imports)]
use download_f32::validate_layer;
#[allow(unused_imports)]
use download_f32::validate_streams;
#[allow(unused_imports)]
use download_f32::validate_values;
