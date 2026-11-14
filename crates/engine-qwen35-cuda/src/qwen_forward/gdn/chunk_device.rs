//! One actual outer-layer recurrence. Host state is published only at its seal.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::session::chunk::GdnChunkMicro;
use super::super::session::chunk::{GdnChunkRow, GdnChunkSeal, GdnChunkStart};
use super::{
    ALL_MIRROR_BYTES, Bf16ProjectionShape, BindingIdentity, BoundLayerKind, Context, DenseFormat, DenseWeightCache,
    DeviceBuffer, DeviceChunkRow, Dimension, DriverError, Error, GateHostOperands, GdnInputLease, GdnInputScratch,
    GdnLayerInput, GdnMatrixKind, GdnMatrixLayout, GdnMatrixRole, GdnOwner, GdnPending, GdnPrior, GdnStateKey,
    GdnStateMirror, GdnWeights, GrRole, HISTORY_ELEMENTS, InputBindingError, LayerId, LeaseClaim, LeasedProjection,
    MirrorAuthority, MirrorStep, ModelBinding, OutNormScale, ProjectedQkvSource, ProjectionKind, ProjectionOperands,
    ProjectionSpec, PromptLayer, PromptProgram, PromptSource, Q5KProjectionShape, Q6KProjectionShape, QkScratch,
    QwenStepTxn, ReadoutClaim, RecurrenceOperands, ResidualReady, Result, STATE_ELEMENTS, Stage, TokenLayer, VALUES,
    allocate, chain, download, download_unchecked, driver_error, pool_enabled, preflight_budget, release, state,
    upload, validate_values, verification,
};
#[cfg(test)]
use super::CHANNELS;
use leleka_cuda_driver::{GdnRowQueue, GdnStateFiniteGuard};
use std::{cell::Cell, rc::Rc};
pub(in crate::qwen_forward) const CHUNK_DEVICE_CHARGE: usize = 2 * STATE_ELEMENTS * 4 + 4;

pub(in crate::qwen_forward) struct ChunkEdge {
    row: GdnChunkRow,
    verified: Option<Rc<super::verification::VerifiedRow>>,
}

/// The device buffer a recurrence step wrote its readout to, with the finite values read back from it.
struct ReadoutDownload<'ctx> {
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
}

pub(super) struct ChunkReadout<'ctx> {
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    row: Rc<()>,
    identity: TokenLayer,
    scope: Rc<()>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Option<Box<[f32]>>,
    verification: Option<Rc<std::cell::RefCell<super::verification::Workspace<'ctx>>>>,
}

pub(in crate::qwen_forward) struct GdnChunkDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    start: GdnChunkStart,
    state: Option<DeviceBuffer<'ctx>>,
    next: Option<DeviceBuffer<'ctx>>,
    guard: Option<GdnStateFiniteGuard<'ctx>>,
    history: Option<Box<[f32]>>,
    cursor: usize,
    inflight: bool,
    valid: bool,
    verification:
        Option<(Rc<std::cell::RefCell<super::verification::Workspace<'ctx>>>, Rc<super::verification::ActiveLease>)>,
    verified_rows: Vec<Rc<super::verification::VerifiedRow>>,
    initial: Option<DeviceBuffer<'ctx>>,
    // Explicit opt-in closed row queue; absent unless `enable_row_queue` ran.
    queue: Option<GdnRowQueue<'ctx>>,
    queue_enabled: bool,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) mod numeric_gpu;

mod mirror_reuse_enabled;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use mirror_reuse_enabled::micro_rows;
#[allow(unused_imports)]
use mirror_reuse_enabled::mirror_reuse_enabled;
mod gdn_chunk_device_methods;
mod native_fused_step;
